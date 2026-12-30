FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016 AS api

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

ARG INSTALL_ML=false

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml requirements-linux-arm64.lock requirements-linux-amd64.lock ./
# Pinned per architecture: arm64 (versions) and amd64 (the same versions, with hashes, which pip
# then verifies for every wheel). Any other architecture is refused rather than left unpinned.
# pip honours hashes in a constraints file from 26.1, so amd64 first installs that pip by its hash.
RUN case "$(uname -m)" in \
        aarch64) cp requirements-linux-arm64.lock /tmp/constraints.txt; echo > /tmp/pip-flags ;; \
        x86_64) cp requirements-linux-amd64.lock /tmp/constraints.txt; echo --require-hashes > /tmp/pip-flags \
            && echo "pip==26.3.1 --hash=sha256:5a08f47025d7d2502ca1434017098ba9ad26ab253cbfde8065aa4accc0d22afb" > /tmp/pip.txt \
            && pip install --no-deps --require-hashes -r /tmp/pip.txt ;; \
        *) echo "unsupported architecture: $(uname -m)" >&2; exit 1 ;; \
    esac
RUN python -c "import tomllib; print(*tomllib.load(open('pyproject.toml','rb'))['project']['dependencies'],sep='\n')" > /tmp/requirements.txt \
    && pip install $(cat /tmp/pip-flags) -c /tmp/constraints.txt -r /tmp/requirements.txt

RUN if [ "$INSTALL_ML" = "true" ]; then \
        python -c "import tomllib; print(*tomllib.load(open('pyproject.toml','rb'))['project']['optional-dependencies']['ml-cpu'],sep='\n')" > /tmp/ml.txt \
        && pip install $(cat /tmp/pip-flags) -c /tmp/constraints.txt --extra-index-url https://download.pytorch.org/whl/cpu -r /tmp/ml.txt; \
    fi
ENV PYTHONPATH=/app/src
COPY src ./src
COPY alembic.ini ./
COPY migrations ./migrations

RUN groupadd --gid 10001 visioniq \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin visioniq \
    && install -d -o 10001 -g 10001 -m 0750 /data/media /models /app/var
USER 10001:10001

CMD ["uvicorn", "visioniq.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
