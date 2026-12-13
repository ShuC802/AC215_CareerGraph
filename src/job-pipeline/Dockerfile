FROM python:3.12-slim-bookworm
COPY --from=ghcr.io/astral-sh/uv:0.11.7 /uv /usr/local/bin/uv
WORKDIR /app
COPY src/job-pipeline/pyproject.toml src/job-pipeline/uv.lock src/job-pipeline/
RUN uv sync --locked --no-dev --project src/job-pipeline
COPY schemas/ schemas/
COPY data/aliases.json data/aliases.json
COPY data/companies.json data/companies.json
COPY shared/ shared/
COPY src/jd-parser/ src/jd-parser/
COPY src/retrieval/ src/retrieval/
COPY src/job-pipeline/ src/job-pipeline/
ENV PATH=/app/src/job-pipeline/.venv/bin:$PATH \
    PYTHONPATH=/app/src/job-pipeline \
    PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
ENTRYPOINT ["python", "-m", "careergraph_jobs"]
