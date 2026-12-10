FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FASTEMBED_CACHE_PATH=/opt/models \
    SKA_DOCS_DIR=/app/data/docs \
    SKA_INDEX_DIR=/data/index \
    SKA_AUDIT_LOG=/data/logs/audit.jsonl \
    SKA_API_KEYS_FILE=/secrets/api_keys.txt

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

# Models are downloaded at build time so containers start offline and fast.
RUN python -c "from fastembed import TextEmbedding; from fastembed.rerank.cross_encoder import TextCrossEncoder; \
TextEmbedding('BAAI/bge-small-en-v1.5'); TextCrossEncoder('Xenova/ms-marco-MiniLM-L-6-v2')"

COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-deps .
COPY data/docs ./data/docs

RUN useradd --uid 10001 --create-home app \
    && mkdir -p /data /secrets \
    && chown -R app:app /data /secrets /opt/models
USER app

EXPOSE 8000 8001
CMD ["uvicorn", "ska.api:app_factory", "--factory", "--host", "0.0.0.0", "--port", "8000"]
