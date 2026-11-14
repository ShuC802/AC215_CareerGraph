FROM python:3.12-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:0.11.7 /uv /usr/local/bin/uv

WORKDIR /app
COPY src/skill-factor/pyproject.toml src/skill-factor/uv.lock src/skill-factor/
RUN uv sync --locked --no-dev --project src/skill-factor

COPY shared/ shared/
COPY src/job-pipeline/careergraph_jobs/ src/job-pipeline/careergraph_jobs/
COPY src/skill-factor/ src/skill-factor/
COPY data/jobs/job.json data/jobs/job.json
COPY data/processed/jd_requirements.jsonl data/processed/jd_requirements.jsonl
COPY data/aliases.json data/aliases.json

ENV PATH=/app/src/skill-factor/.venv/bin:$PATH \
    PYTHONPATH=/app/src/skill-factor:/app/src/job-pipeline \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

ENTRYPOINT ["python", "-m", "skill_factor"]
