# Build from the repo root so schemas/, shared/ and data/ are available:
#   docker build -f src/resume-extractor/Dockerfile -t careergraph-resume-extractor .
FROM python:3.12-slim

RUN pip install --no-cache-dir uv

WORKDIR /app
COPY src/resume-extractor/pyproject.toml src/resume-extractor/
RUN uv pip install --system -r src/resume-extractor/pyproject.toml --extra dev

COPY schemas/ schemas/
COPY shared/ shared/
COPY data/aliases.json data/aliases.json
COPY src/resume-extractor/ src/resume-extractor/

WORKDIR /app/src/resume-extractor
# Default: offline run on the example resume. Override the command to use a real resume + the API.
CMD ["python", "extract.py", "tests/example_resume.txt", "--role", "DE", "--level", "new_grad", \
     "--layout", "tests/example_llm_layout.json", "--out", "/app/out"]
