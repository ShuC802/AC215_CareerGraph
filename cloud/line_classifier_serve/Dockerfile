# Build with the repository root as the Docker context (see cloudbuild.yaml):
#   gsutil cp gs://<bucket>/careergraph/ml/line-classifier/v5/*.pt cloud/line_classifier_serve/model/
#   docker build -f cloud/line_classifier_serve/Dockerfile .
FROM python:3.12-slim-bookworm
WORKDIR /app
# CPU-only PyTorch: the service scores ~60 short lines per JD; a GPU is not needed.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch==2.5.1" \
 && pip install --no-cache-dir "transformers==4.46.3" "numpy>=1.26,<2.2"
ENV HF_HOME=/app/hf PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
# Bake the base encoder and tokenizer into the image: no download at startup.
RUN python -c "from transformers import AutoModel, AutoTokenizer as T; m='BAAI/bge-small-en-v1.5'; AutoModel.from_pretrained(m); T.from_pretrained(m)"
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
COPY src/jd-parser/cg_v5.py src/jd-parser/fix_lines.py src/jd-parser/select_v5.py /app/src/jd-parser/
COPY cloud/line_classifier_serve/server.py /app/cloud/line_classifier_serve/server.py
COPY cloud/line_classifier_serve/model/ /app/model/
RUN test -f /app/model/model3label_v5_s1.pt && test -f /app/model/model3label_v5_s2.pt \
 && test -f /app/model/model3label_v5_s3.pt
ENV MODEL_DIR=/app/model PORT=8080
EXPOSE 8080
ENTRYPOINT ["python", "cloud/line_classifier_serve/server.py"]
