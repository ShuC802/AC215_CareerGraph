FROM us-central1-docker.pkg.dev/ms3-run-513900/ms3/line-classifier-train@sha256:1c00c2d7aa9b9f67c6b4b71782ea5526dccc69ae9dc11bc21dfe05b1fb04234f

COPY cloud/line_classifier_serve/server.py /app/cloud/line_classifier_serve/server.py
COPY cloud/line_classifier_serve/model/ /app/model/

RUN test -f /app/model/head.pt && test -f /app/model/encoder/config.json

ENV MODEL_DIR=/app/model PORT=8080
EXPOSE 8080
ENTRYPOINT ["/app/.venv/bin/python", "cloud/line_classifier_serve/server.py"]
