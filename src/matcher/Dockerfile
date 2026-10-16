# Build from the repo root so schemas/, shared/ and data/ are available:
#   docker build -f src/matcher/Dockerfile -t careergraph-matcher .
FROM python:3.12-slim

RUN pip install --no-cache-dir uv

WORKDIR /app
COPY src/matcher/pyproject.toml src/matcher/
RUN uv pip install --system -r src/matcher/pyproject.toml --extra dev

COPY schemas/ schemas/
COPY shared/ shared/
COPY data/aliases.json data/aliases.json
COPY data/labels/ data/labels/
COPY src/matcher/ src/matcher/

WORKDIR /app/src/matcher
# Default: offline run (no LLM, no credentials) of all test resumes x labeled jobs.
# Live run: mount gcloud credentials at runtime and pass OPENAI_BASE_URL / OPENAI_MODEL, then
#   docker run ... careergraph-matcher python run_fixtures.py
CMD ["python", "run_fixtures.py", "--offline", "--out", "/app/out/fixtures"]
