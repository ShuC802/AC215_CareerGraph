# Training image for the v5 line classifier (Vertex AI pipeline steps; GPU: one T4).
# Build with the repository root as the context:  bash scripts/setup.sh train-image
# The PyTorch base image carries CUDA/cuDNN; Vertex mounts the NVIDIA driver at run time.
FROM pytorch/pytorch:2.5.1-cuda12.1-cudnn9-runtime
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HOME=/app/hf \
    MLFLOW_DISABLE_TELEMETRY=true DO_NOT_TRACK=true MLFLOW_DISABLE_AGENT_HINT=1
# Same transformers as the serving image (cloud/line_classifier_serve), so checkpoints load identically.
RUN pip install --no-cache-dir "transformers==4.46.3" "numpy>=1.26,<2.2" "scikit-learn==1.5.2" \
    "mlflow==3.18.1" "google-cloud-storage>=2.18,<4"
# Bake the base encoder into the image: no download during training, and the same weights every run.
RUN python -c "from transformers import AutoModel, AutoTokenizer as T; m='BAAI/bge-small-en-v1.5'; AutoModel.from_pretrained(m); T.from_pretrained(m)"
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
COPY src/jd-parser/cg_v5.py src/jd-parser/fix_lines.py src/jd-parser/select_v5.py /app/src/jd-parser/
COPY src/line-classifier/tracking.py src/line-classifier/v5_data.py src/line-classifier/v5_eval.py \
     src/line-classifier/v5_train.py src/line-classifier/deploy.py /app/src/line-classifier/
COPY cloud/line_classifier_train/steps.py /app/cloud/line_classifier_train/steps.py
# The deploy step computes the served-model fingerprint with the server's own function.
COPY cloud/line_classifier_serve/server.py /app/cloud/line_classifier_serve/server.py
# Recorded on every MLflow run (tags source_commit, image).
ARG SOURCE_COMMIT=unknown
ARG IMAGE=unknown
ENV SOURCE_COMMIT=$SOURCE_COMMIT TRAIN_IMAGE=$IMAGE
ENTRYPOINT ["python", "/app/cloud/line_classifier_train/steps.py"]
