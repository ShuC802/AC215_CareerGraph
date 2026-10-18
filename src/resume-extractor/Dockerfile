# Build from the repo root so schemas/, shared/ and data/ are available:
#   docker build -f src/resume-extractor/Dockerfile -t careergraph-resume-extractor .
FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir uv

WORKDIR /app
COPY src/resume-extractor/pyproject.toml src/resume-extractor/
RUN uv pip install --system -r src/resume-extractor/pyproject.toml --extra dev

COPY schemas/ schemas/
COPY shared/ shared/
COPY src/resume-extractor/ src/resume-extractor/

WORKDIR /app/src/resume-extractor
# Default: offline run on the example resume. Override the command to use a real resume + the API.
CMD ["python", "extract.py", "tests/example_resume.txt", \
     "--layout", "tests/example_llm_layout.json", "--out", "/app/out"]
