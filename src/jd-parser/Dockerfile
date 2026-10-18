# Build with the repository root as Docker context.
FROM python:3.12-slim-bookworm
COPY --from=ghcr.io/astral-sh/uv:0.11.7 /uv /usr/local/bin/uv
WORKDIR /app
ENV PYTHONUNBUFFERED=1
COPY src/jd-parser/pyproject.toml src/jd-parser/
RUN uv pip install --system --no-cache -r src/jd-parser/pyproject.toml
COPY schemas/ schemas/
COPY shared/ shared/
COPY data/ data/
COPY src/jd-parser/ src/jd-parser/
WORKDIR /app/src/jd-parser
ENTRYPOINT ["python", "parse_jobs.py"]
