FROM python:3.12-slim-bookworm
COPY --from=ghcr.io/astral-sh/uv:0.11.7 /uv /usr/local/bin/uv
WORKDIR /app
ENV PYTHONUNBUFFERED=1
COPY pyproject.toml ./
RUN uv pip install --system --no-cache -r pyproject.toml
COPY schemas/schemas/ ./
ENTRYPOINT ["python", "parse_jobs.py"]
