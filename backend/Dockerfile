FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016 AS api

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

ARG INSTALL_ML=false

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml requirements-linux-arm64.lock ./
RUN if [ "$(uname -m)" = "aarch64" ]; then cp requirements-linux-arm64.lock /tmp/constraints.txt; else touch /tmp/constraints.txt; fi
RUN python -c "import tomllib; print(*tomllib.load(open('pyproject.toml','rb'))['project']['dependencies'],sep='\n')" > /tmp/requirements.txt \
    && pip install -c /tmp/constraints.txt -r /tmp/requirements.txt

RUN if [ "$INSTALL_ML" = "true" ]; then \
        python -c "import tomllib; print(*tomllib.load(open('pyproject.toml','rb'))['project']['optional-dependencies']['ml-cpu'],sep='\n')" > /tmp/ml.txt \
        && pip install -c /tmp/constraints.txt --extra-index-url https://download.pytorch.org/whl/cpu -r /tmp/ml.txt; \
    fi
ENV PYTHONPATH=/app/src
COPY src ./src
COPY alembic.ini ./
COPY migrations ./migrations

CMD ["uvicorn", "visioniq.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
