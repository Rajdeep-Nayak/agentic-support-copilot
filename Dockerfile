FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_PATH=/app/.cache/fastembed \
    PORT=7860
WORKDIR /app

COPY pyproject.toml requirements.lock ./
RUN mkdir app mcp_server && pip install --no-cache-dir -c requirements.lock . && rm -rf app mcp_server build
COPY app ./app
COPY mcp_server ./mcp_server
COPY data ./data
# Bake the embedding and reranker models into the image so cold starts don't download them.
RUN python -c "from app.embeddings import embed_query, rerank; embed_query('warmup'); rerank('a', ['b'])"

# uid 1000: what Hugging Face Spaces runs containers as.
RUN useradd --create-home --uid 1000 appuser && chown -R appuser /app
USER appuser
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health')"
# One container: prepares the database, starts the MCP server, serves the API and web UI.
# docker compose runs api and mcp as separate services instead (see docker-compose.yml).
CMD ["python", "-m", "app.serve"]
