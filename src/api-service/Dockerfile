FROM python:3.12-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:0.11.7 /uv /usr/local/bin/uv
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates tesseract-ocr tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY src/api-service/pyproject.toml src/api-service/uv.lock src/api-service/
RUN uv sync --locked --no-dev --project src/api-service

COPY schemas/ schemas/
COPY shared/ shared/
COPY src/api-service/ src/api-service/
COPY src/retrieval/ src/retrieval/
COPY src/job-pipeline/careergraph_jobs/ src/job-pipeline/careergraph_jobs/
COPY src/resume-extractor/ src/resume-extractor/
COPY src/matcher/ src/matcher/
COPY src/recommender/ src/recommender/
COPY src/skill-factor/skill_factor/ src/skill-factor/skill_factor/
COPY data/jobs/job.json data/jobs/job.json
COPY data/processed/jd_requirements.jsonl data/processed/jd_requirements.jsonl
COPY data/processed/job_embeddings.jsonl data/processed/job_embeddings.jsonl
COPY data/aliases.json data/aliases.json
COPY data/demo/sample_resume_profile.json data/demo/sample_resume_profile.json

RUN useradd --system --uid 10001 --home-dir /app app \
    && mkdir -p /app/runtime \
    && chown app:app /app/runtime
USER app

ENV PATH=/app/src/api-service/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 LLM_CACHE_DIR=/app/runtime/llm-cache
EXPOSE 8000
CMD ["uvicorn", "app:app", "--app-dir", "src/api-service", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
