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
| 3 | Evals: 75 policy questions + 30 agent tasks, retrieval ablations, action/handoff checks, LLM-as-judge, CI quality gate; pluggable model provider (Claude, or free Groq / Gemini tiers) | ✅ |
| 4 | ML depth: Qwen3-0.6B LoRA-fine-tuned as the triage router, served with vLLM (JSON-schema constrained), evaluated against the 120B model on a hand-written test set. See [router/](router/README.md) | 🧪 built, first GPU run pending |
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

## Evals

```bash
python -m evals.run retrieval          # no API key needed
python -m evals.run all --smoke --gate # what CI runs on every PR
python -m evals.run all --reps 3       # full set, 3 repetitions, with 95% intervals
```

| Suite | What it measures | How it's graded |
|---|---|---|
| `retrieval` | hit@1/3/5 and MRR for random, dense-only, keyword-only, hybrid, and hybrid + rerank | Does a top-k chunk contain the exact evidence phrase from the policy |
| `qa` (`/ask`) | facts correct, cites sources, citations valid, faithful, abstains on 5 unanswerable questions | Fact strings + citation parsing; judge model for faithfulness |
| `agent` (`/chat`) | task success, acts when allowed, holds when not, handoff accuracy, no leaked secrets, faithful | Requested tool calls compared as sets; judge for faithfulness |

How the harness stays honest:

- **Outcomes, not paths.** Agent tasks grade *which* data-changing actions were requested (set comparison, with explicit acceptable alternatives for ambiguous asks), not the order of tool calls.
- **Both directions.** 7 tasks require an action, 20 require holding back, and 3 require a handoff. The hold cases include delivered orders, purchases outside the return window, prompt injection and another customer's order, so "always act" and "never act" both score badly. Tests check the grader with oracle and null baselines.
- **Isolated state.** The database is reseeded before every agent task.
- **Errors aren't zeros.** Crashes and timeouts go to `errors.jsonl`, not into the scores; truncations and refusals are counted separately.
- **Every run is traceable.** `results.jsonl` stores each case's full transcript, judge reasoning, tokens, latency and cost.
- **The judge sees what the system saw** (retrieved excerpts or tool results), and the reply under review is fenced as data.

Thresholds live in `evals/thresholds.json`; CI fails the PR if any metric drops below them.

## Model providers

`LLM_PROVIDER=auto` uses Claude when `ANTHROPIC_API_KEY` is set. Without it, set `GROQ_API_KEY` (free from console.groq.com; `gpt-oss-120b` answers, `gpt-oss-20b` judges) or `GEMINI_API_KEY` (free from Google AI Studio, but only ~20 requests a day per model, fine for trying the app, too few for evals). Both go through the OpenAI-compatible API. OpenRouter or a local Ollama work the same way with `LLM_API_KEY`, `COMPAT_BASE_URL` and `COMPAT_MODEL`. A daily-quota 429 fails fast as `QuotaExhausted` instead of retrying for minutes.

CI runs the retrieval evals on every push (deterministic, no key). The Q&A and agent evals spend model quota, so they run weekly, from the Actions tab, or on a PR labelled `run-model-evals`. The agent, triage, `/ask` and the eval judge only see one small interface (`app/providers.py`), and conversation state stays in one format, so switching providers needs no code change.

## Run it locally

```bash
cp .env.example .env          # add ANTHROPIC_API_KEY, or a free GROQ_API_KEY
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
