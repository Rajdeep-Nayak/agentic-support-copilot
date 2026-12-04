FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_PATH=/app/.cache/fastembed
WORKDIR /app

COPY pyproject.toml ./
RUN pip install --no-cache-dir .
COPY app ./app
COPY data ./data
# Bake the embedding and reranker models into the image so cold starts don't download them.
RUN python -c "from app.embeddings import embed_query, rerank; embed_query('warmup'); rerank('a', ['b'])"

RUN useradd --create-home appuser && chown -R appuser /app
USER appuser
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
