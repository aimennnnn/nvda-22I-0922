FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src GIT_PYTHON_REFRESH=quiet
WORKDIR /app

# dependencies first, so this layer is cached when only the code changes
COPY requirements.txt requirements-dev.txt ./
RUN pip install --no-cache-dir -r requirements-dev.txt

COPY pytest.ini ./
COPY src ./src
COPY tests ./tests
COPY scripts ./scripts

ARG APP_VERSION=dev
ARG GIT_COMMIT=unknown
ENV APP_VERSION=$APP_VERSION GIT_COMMIT=$GIT_COMMIT

# run as a normal user, not root; these folders are where the volumes get mounted
RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /models /state /evidence /data \
    && chown -R appuser /app /models /state /evidence
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=2)"
CMD ["uvicorn", "nvda.api:app", "--host", "0.0.0.0", "--port", "8000"]
