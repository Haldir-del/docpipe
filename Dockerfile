# syntax=docker/dockerfile:1
#
# Build the native C++ chunker in a builder stage, then ship a slim runtime
# image with only the Python virtualenv and the compiled library.
FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Build the wheel from source. Package data includes docpipe/static/* and
# docpipe/_native/*, so the native library must exist before `pip install`.
COPY pyproject.toml README.md requirements.txt ./
COPY docpipe ./docpipe
COPY cpp ./cpp
COPY scripts ./scripts

# Build the shared library into the source tree first so setuptools includes it
# as package data. runpy avoids importing docpipe before its deps are installed.
RUN python -c "import runpy; runpy.run_path('docpipe/build.py')['build']()"

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
RUN pip install --upgrade pip \
    && pip install ".[local-embeddings,upload,docs]"

# Fail the build if the compiled library did not make it into the wheel.
# Run from /tmp so Python imports the installed package, not the source tree.
RUN cd /tmp && python -c "from docpipe.native import get_native; native = get_native(); assert native is not None, 'native chunker missing from wheel'; print('native chunker', native.version)"


FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DOCPIPE_DATA_DIR=/data \
    PATH="/opt/venv/bin:$PATH"

COPY --from=builder /opt/venv /opt/venv
COPY docker/entrypoint.sh /usr/local/bin/docpipe-entrypoint

RUN chmod +x /usr/local/bin/docpipe-entrypoint \
    && useradd --create-home --uid 10001 docpipe \
    && mkdir -p /data \
    && chown -R docpipe:docpipe /data

USER docpipe
WORKDIR /home/docpipe

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=3)"

ENTRYPOINT ["docpipe-entrypoint"]
CMD ["python", "-m", "docpipe", "serve", "--host", "0.0.0.0", "--port", "8000"]
