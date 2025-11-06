FROM python:3.12-slim

ARG APP_HOME=/app
WORKDIR ${APP_HOME}

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-pytorch.txt ${APP_HOME}/
RUN python -m pip install --upgrade pip && \
    python -m pip install -r requirements-pytorch.txt

COPY models/pytorch_suicide ${APP_HOME}/models/pytorch_suicide
COPY tests/fixtures/baseline_sample.json ${APP_HOME}/tests/fixtures/baseline_sample.json
COPY artifacts ${APP_HOME}/artifacts
COPY configs/schema.yml ${APP_HOME}/configs/schema.yml

ENTRYPOINT ["python", "-m", "models.pytorch_suicide.cli"]
CMD ["predict"]
