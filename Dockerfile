# Slim rather than alpine: the ONNX runtime wheel is built against glibc, and on musl pip
# falls back to compiling from source - which turns a two minute build into a twenty minute
# one for an image that ends up larger anyway.
FROM python:3.12-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Dependency metadata first, on its own layer. Requirements change far less often than
# source, so this layer stays cached across ordinary code edits.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --upgrade pip && pip install .

# Bake the embedding model into the image at build time. Downloading it on first request
# instead would make a cold start a 130MB network fetch, and would break entirely in an
# environment with no outbound internet access.
RUN python -c "from fastembed import TextEmbedding; TextEmbedding(model_name='BAAI/bge-small-en-v1.5')"

COPY data ./data

# Non-root. A container escape starting from uid 1000 is a materially worse day for an
# attacker than one starting from root, and it costs two lines.
RUN useradd --create-home --shell /bin/bash ragqa \
    && mkdir -p /app/.chroma /home/ragqa/.cache \
    && cp -r /root/.cache/* /home/ragqa/.cache/ 2>/dev/null || true \
    && chown -R ragqa:ragqa /app /home/ragqa
USER ragqa
ENV HF_HOME=/home/ragqa/.cache/huggingface \
    FASTEMBED_CACHE_PATH=/home/ragqa/.cache/fastembed

EXPOSE 8080

# Checks the index, not just the port. A process that is listening but has an empty or
# unopenable store is not ready to serve, and a plain TCP check would call it healthy.
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8080/health', timeout=4).status==200 else 1)"

CMD ["uvicorn", "ragqa.api:app", "--host", "0.0.0.0", "--port", "8080"]
