# CloudGuard container image: the Streamlit UI over the read-only agent, mock mode by default.
#
#   docker build -t cloudguard:dev .
#   docker run --rm -p 8501:8501 cloudguard:dev            # then open http://localhost:8501
#
# Runs as a non-root user and needs no writable root filesystem: audit log and proposals go to
# /data, Streamlit and fastembed caches go to /tmp. Kubernetes mounts both as emptyDir volumes
# (k8s/deployment.yaml). No secrets are baked in: GEMINI_API_KEY is injected at runtime only.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Dependencies first, so code-only changes reuse this layer.
COPY pyproject.toml README.md ./
COPY src ./src
# Editable install keeps tools.REPO_ROOT == /app, which is where mock/, corpus/ and
# ground_truth.json are read from at runtime.
RUN pip install -e ".[agent]"

COPY app ./app
COPY mock ./mock
COPY corpus ./corpus
COPY docs ./docs
COPY ground_truth.json ./

RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin cloudguard \
    && mkdir -p /data \
    && chown 10001:10001 /data

ENV PYTHONPATH=/app \
    HOME=/tmp \
    FASTEMBED_CACHE_PATH=/tmp/fastembed_cache \
    CLOUDGUARD_MODE=mock \
    CLOUDGUARD_AUDIT_LOG=/data/audit_log.jsonl \
    CLOUDGUARD_PROPOSALS=/data/proposals.jsonl

USER 10001
EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4).status == 200 else 1)"

CMD ["streamlit", "run", "app/streamlit_app.py", \
     "--server.port=8501", "--server.address=0.0.0.0", \
     "--server.headless=true", "--browser.gatherUsageStats=false"]
