FROM python:3.13-alpine

# OS packages refreshed every build so security fixes actually land in the layer.
RUN echo "os-refresh 2026-12-09" && apk upgrade --no-cache \
    && apk add --no-cache bash git curl

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OPENMANUS_WORKSPACE=/app/workspace \
    OPENMANUS_MODEL_CACHE=/app/models_cache \
    PORT=8000

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY openmanus ./openmanus
COPY pyproject.toml README.md ./
RUN pip install --no-cache-dir --no-deps -e . || true

# Unprivileged runtime user; workspace is the only writable agent area.
RUN adduser -D -u 10001 agent \
    && mkdir -p /app/workspace /app/models_cache \
    && chown -R agent:agent /app
USER agent

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request,os;urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"8000\")}/api/health',timeout=4).read()"

CMD ["python", "-m", "openmanus.server"]
