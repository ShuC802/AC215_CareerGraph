# Build from the repo root (needs schemas/, shared/, data/ and src/matcher/):
#   docker build -f src/recommender/Dockerfile -t careergraph-recommender .
FROM python:3.12-slim

RUN pip install --no-cache-dir uv

WORKDIR /app
COPY src/recommender/pyproject.toml src/recommender/
RUN uv pip install --system -r src/recommender/pyproject.toml --extra dev

COPY schemas/ schemas/
COPY shared/ shared/
COPY data/aliases.json data/aliases.json
COPY data/labels/ data/labels/
COPY src/matcher/ src/matcher/
COPY src/recommender/ src/recommender/

WORKDIR /app/src/recommender
# Default: reports for all test resumes, matcher run offline (no LLM, no credentials).
CMD ["python", "run_fixtures.py", "--offline", "--out", "/app/out/recommendations"]
