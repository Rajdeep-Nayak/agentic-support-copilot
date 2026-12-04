# Support Copilot

An agentic customer support copilot for **NovaMart**, a fictional Indian online store. It answers
customer questions from policy documents, and (in later phases) takes actions such as order lookups
and refunds through MCP tools, with human approval for risky steps, evals gating every PR, and
full tracing.

## Status

| Phase | What | State |
|---|---|---|
| 1 | Core RAG: chunking, hybrid search (pgvector + Postgres full-text, RRF fusion), cross-encoder rerank, grounded answers with citations | ✅ |
| 2 | Agent: LangGraph state machine, MCP tool server, human approval for refunds and cancellations, structured triage, Postgres-checkpointed memory | ✅ |
| 3 | Evals: ~150-ticket golden set, LLM-as-judge + tool-call checks, CI quality gate | ⏳ |
| 4 | ML depth: fine-tuned small model as ticket router, served with vLLM, cost/latency comparison | ⏳ |
| 5 | Production: OpenTelemetry tracing, Grafana dashboards, guardrails, rate limits, cloud deploy, load test | ⏳ |

## Architecture

### Retrieval (phase 1)

```
question ─▶ FastAPI /ask ─┬─▶ dense search (bge-small embeddings, pgvector HNSW) ─┐
                          └─▶ sparse search (Postgres tsvector, BM25-like)    ─────┴─▶ RRF fusion
                                                                                         │
                               cross-encoder rerank (ms-marco-MiniLM) ◀──────────────────┘
                                          │
                                          ▼
                         Claude answers only from excerpts, cites [doc#chunk]
```

### Agent (phase 2)

```
customer ─▶ POST /chat ─▶ LangGraph (state checkpointed in Postgres after every node)
                            │
                            ├─ triage: Claude structured output → intent, priority, sentiment, needs_human
                            │            └─ needs_human ─▶ handoff to a person
                            ├─ agent:  Claude with tools ◀───────────────┐
                            └─ tools:  read-only → run now               │
                                       destructive → pause ─▶ supervisor ─┘
                                                     POST /threads/{id}/decisions
                                         │
                                         ▼
                      MCP server "novamart-ops" (streamable HTTP, :8001/mcp)
                      search_policies · list_customer_orders · get_order · cancel_order · issue_refund
                                         │
                                         ▼
                      Postgres: orders, refunds (business rules enforced here)
```

Design choices worth knowing:

- **The approval policy lives with the tool.** Tools that change data carry MCP's `destructive_hint`; the agent pauses on any such call. Adding a new risky tool needs no agent change.
- **The model never chooses whose account it acts on.** `customer_id` is stripped from the tool schemas Claude sees and injected from the authenticated session on every call.
- **Rules are enforced in the database layer**, not the prompt: refunds can't exceed what's left on an order, can't happen before delivery, and orders can't be read across customers. The tool returns the rule as readable text so the agent can explain it.
- **Approval survives restarts.** The graph pauses with `interrupt()`; the conversation can resume hours later from another process because state lives in Postgres.
- **One audit trail.** Every tool call is recorded with its arguments, outcome and whether a human approved it.

## Run it locally

```bash
cp .env.example .env          # add ANTHROPIC_API_KEY
docker compose up -d --build  # Postgres + pgvector and the API
make ingest                   # chunk, embed and load data/policies/*.md
make seed                     # demo customers C001-C003 and their orders

# Phase 1: one-shot policy question
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "How long does a UPI refund take?"}' | jq

# Phase 2: a conversation with the agent (X-Customer-Id stands in for real auth)
curl -s localhost:8000/chat -H 'content-type: application/json' -H 'X-Customer-Id: C001' \
  -d '{"thread_id": "demo-1", "message": "My Airdopes NM1001 stopped working, I want my money back"}' | jq
# → status "awaiting_approval" with the pending issue_refund call

# A supervisor approves (or declines with a note), and the agent finishes the turn
curl -s localhost:8000/threads/demo-1/decisions -H 'content-type: application/json' \
  -H "X-Supervisor-Key: $SUPERVISOR_KEY" \
  -d '{"decisions": {"<pending action id>": {"approved": true}}}' | jq
```

## Develop

```bash
python -m venv .venv && . .venv/bin/activate
make install   # runtime + dev deps
make lint test # integration tests run when Postgres is reachable at DATABASE_URL
```
