# syntax=docker/dockerfile:1
ARG WITH_TF=0

FROM python:3.12-slim AS builder
ARG WITH_TF=0
ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /build
COPY pyproject.toml README.md ./
COPY btc_forecast ./btc_forecast
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --upgrade pip \
    && /opt/venv/bin/pip install ".[service]" \
    && if [ "$WITH_TF" = "1" ]; then /opt/venv/bin/pip install ".[tf]"; fi

FROM python:3.12-slim AS api
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
WORKDIR /app
RUN useradd --uid 10001 --create-home --shell /usr/sbin/nologin appuser
COPY --from=builder /opt/venv /opt/venv
COPY pyproject.toml README.md ./
COPY btc_forecast ./btc_forecast
COPY configs ./configs
COPY data ./data
RUN mkdir -p artifacts reports logs && chown -R appuser:appuser /app /opt/venv
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"
CMD uvicorn btc_forecast.service.api:app --host 0.0.0.0 --port 8000

FROM api AS ops
ARG WITH_TF=0
USER root
RUN /opt/venv/bin/pip install --no-cache-dir ".[mlops]" ".[download]" \
    && if [ "$WITH_TF" = "1" ]; then /opt/venv/bin/pip install --no-cache-dir ".[tf]"; fi \
    && chown -R appuser:appuser /opt/venv
USER appuser
CMD ["python", "-m", "btc_forecast", "retrain-loop", "--interval-hours", "24"]
