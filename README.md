# Support Copilot

An agentic customer support copilot for **NovaMart**, a fictional Indian online store. It answers
customer questions from policy documents, and (in later phases) takes actions such as order lookups
and refunds through MCP tools, with human approval for risky steps, evals gating every PR, and
full tracing.

## Status

| Phase | What | State |
|---|---|---|
| 1 | Core RAG: chunking, hybrid search (pgvector + Postgres full-text, RRF fusion), cross-encoder rerank, grounded answers with citations | ✅ in progress |
| 2 | Agent: LangGraph workflow, MCP tool servers, human approval for refunds, structured outputs, memory | ⏳ |
| 3 | Evals: ~150-ticket golden set, LLM-as-judge + tool-call checks, CI quality gate | ⏳ |
| 4 | ML depth: fine-tuned small model as ticket router, served with vLLM, cost/latency comparison | ⏳ |
| 5 | Production: OpenTelemetry tracing, Grafana dashboards, guardrails, rate limits, cloud deploy, load test | ⏳ |

## Architecture (phase 1)

```
question ─▶ FastAPI /ask ─┬─▶ dense search (bge-small embeddings, pgvector HNSW) ─┐
                          └─▶ sparse search (Postgres tsvector, BM25-like)    ─────┴─▶ RRF fusion
                                                                                         │
                               cross-encoder rerank (ms-marco-MiniLM) ◀──────────────────┘
                                          │
                                          ▼
                         Claude answers only from excerpts, cites [doc#chunk]
```

## Run it locally

```bash
cp .env.example .env          # add ANTHROPIC_API_KEY
docker compose up -d --build  # Postgres + pgvector and the API
make ingest                   # chunk, embed and load data/policies/*.md
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "How long does a UPI refund take?"}' | jq
```

## Develop

```bash
python -m venv .venv && . .venv/bin/activate
make install   # runtime + dev deps
make lint test # integration tests run when Postgres is reachable at DATABASE_URL
```
