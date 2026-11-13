# Built from the folder that prepare_build.py assembles (same layout as the repository, plus models/).
FROM python:3.12-slim-bookworm

WORKDIR /app
COPY src/line-classifier-api/requirements.txt src/line-classifier-api/requirements.txt
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 \
    && pip install --no-cache-dir -r src/line-classifier-api/requirements.txt

COPY schemas/models.py schemas/models.py
COPY src/jd-parser/clause_router.py src/jd-parser/clause_router.py
COPY src/line-classifier/ src/line-classifier/
COPY src/line-classifier-api/app.py src/line-classifier-api/app.py
COPY models/ models/

RUN useradd --system --uid 10001 --home-dir /app app && chown -R app:app /app
USER app

# Offline: the model folders contain everything; nothing is downloaded at start-up.
ENV MODEL_DIR=/app/models/served PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2
EXPOSE 8080
CMD ["sh", "-c", "exec uvicorn app:app --app-dir src/line-classifier-api --host 0.0.0.0 --port ${PORT:-8080} --workers 1"]
