# Support Copilot

An agentic customer support copilot for **NovaMart**, a fictional Indian online store. It answers
questions from policy documents with citations, acts on orders (refunds, cancellations) through
MCP tools, and pauses every action that moves money until a human supervisor approves it. Retrieval evals
gate every PR, and every turn is traced from the HTTP request down to the database.

**Live demo:** _link goes here once the Space is up_ · [How to deploy your own](#deploy)

![The live demo: a customer asks for a refund, the agent checks policy and the order, and the refund waits in the supervisor panel](docs/screenshots/demo-approval.png)

In the demo you play both sides. As one of three customers you chat with the agent, then as the
supervisor you approve, decline, or approve a smaller amount, and watch the order change. Each
visitor gets a private copy of the data.

## Status

| Phase | What | State |
|---|---|---|
| 1 | Core RAG: chunking, hybrid search (pgvector + Postgres full-text, RRF fusion), cross-encoder rerank, grounded answers with citations | ✅ |
| 2 | Agent: LangGraph state machine, MCP tool server, human approval for refunds and cancellations, structured triage, Postgres-checkpointed memory | ✅ |
| 3 | Evals: policy Q&A, agent tasks, retrieval ablations, action and handoff checks, LLM-as-judge, CI quality gate; pluggable model provider (Claude, or free Groq / Gemini tiers) | ✅ |
| 4 | ML depth: Qwen3-0.6B LoRA-fine-tuned as the triage router, served with vLLM (JSON-schema constrained), evaluated against the 120B model on a hand-written test set. See [router/](router/README.md) | 🧪 built, first GPU run pending |
| 5 | Production: web UI, signed sessions and per-visitor sandboxes, guardrails, rate limits, OpenTelemetry tracing across services, Prometheus + Grafana, load test, connection pooling, single-container deploy to Hugging Face Spaces | ✅ |

## Results

Retrieval, measured on 96 answerable policy questions over 9 documents (`python -m evals.run retrieval`):

| Variant | hit@1 | hit@3 | hit@5 | MRR@5 | p50 latency |
|---|---|---|---|---|---|
| Random chunks | 0.000 | 0.010 | 0.094 | 0.023 | – |
| Dense only (bge-small, pgvector) | 0.760 | 0.906 | 0.969 | 0.841 | 14 ms |
| Keyword only (Postgres full-text) | 0.552 | 0.906 | 0.948 | 0.723 | 1 ms |
| Hybrid (RRF fusion) | 0.792 | 0.958 | 0.979 | 0.868 | 14 ms |
| **Hybrid + cross-encoder rerank** | **0.854** | **0.969** | **0.979** | **0.912** | 540 ms |

What moved the numbers, and what didn't:

- **Harder data first.** Phase 5 added four messier documents (a warranty table, a membership
  doc, sale terms that *override* the general return windows, an FAQ) and 26 questions, several
  needing two documents or an overriding rule. Hybrid + rerank hit@1 fell from 0.929 (70 questions,
  5 docs) to 0.844: the old set had stopped telling improvements apart.
- **Contextual chunk headers** (each chunk starts with `Document title > Section`) lifted every
  variant: dense 0.719 → 0.760, hybrid 0.729 → 0.792, reranked 0.844 → 0.854 hit@1. A chunk read
  alone now says that "returns within 7 days" is about *sale* purchases.
- **Bigger rerankers didn't pay.** A larger candidate pool (25) gave the same scores at 2× the
  latency; `bge-reranker-base` matched hit@1 with lower MRR at 6.6× the latency; `jina-reranker-v1-turbo`
  was worse (0.729). The 22M-parameter MiniLM stays.

Q&A, agent and triage scores need a model key; the CI gate runs them weekly and on labelled PRs.
The site's [Evals tab](app/web/evals.json) shows the latest published run.

## Architecture

### Retrieval (phase 1)

```
question ─▶ FastAPI /ask ─┬─▶ dense search (bge-small embeddings, pgvector HNSW) ─┐
                          └─▶ sparse search (Postgres tsvector, BM25-like)    ─────┴─▶ RRF fusion
                                                                                         │
                               cross-encoder rerank (ms-marco-MiniLM) ◀──────────────────┘
                                          │
                                          ▼
                         The model answers only from excerpts, cites [doc#chunk]
```

### Agent (phase 2, hardened in phase 5)

```
browser ─▶ POST /chat/stream (signed session) ─▶ rate limits ─▶ guardrails (redact OTPs, cards)
             │  server-sent events: triage, tool calls, results, awaiting_approval, reply
             ▼
          LangGraph, one turn per thread at a time (Postgres advisory lock),
          state checkpointed in Postgres after every node
             │
             ├─ triage: intent, priority, sentiment, needs_human (reads the last few turns)
             │            └─ needs_human ─▶ handoff to a person
             ├─ agent:  model with tools ◀──────────────────────────────┐
             └─ tools:  read-only → run now (in parallel)               │
                        destructive → pause ─▶ supervisor queue ────────┘
                                      GET /approvals · approve, decline, or approve with a new amount
                         │
                         ▼
          MCP server "novamart-ops" (streamable HTTP; trace context propagates across the hop)
          search_policies · list_customer_orders · get_order · cancel_order · issue_refund
                         │
                         ▼
          Postgres: orders and refunds, business rules enforced here
```

Design choices worth knowing:

- **The approval policy lives with the tool.** Tools that change data carry MCP's `destructive_hint`; the agent pauses on any such call. Adding a new risky tool needs no agent change.
- **The model never chooses whose account it acts on.** `customer_id` is stripped from the tool schemas the model sees and injected from the signed session on every call.
- **Rules are enforced in the database layer**, not the prompt: refunds can't exceed what's left on an order, can't happen before delivery, after the return window, on replacement-only items or on unpaid COD orders, a replayed tool call pays once, and orders can't be read across customers. The tool returns the rule as readable text so the agent can explain it.
- **Approval survives restarts.** The graph pauses with `interrupt()`; the conversation can resume hours later from another process because state lives in Postgres.
- **Supervisors can approve with changes.** A refund can be approved for less than requested (only `amount_inr` and `reason` are editable, and a decline can't carry edits); the agent is told what changed and why.
- **One turn per conversation at a time.** Two concurrent requests on one thread would both run from the same checkpoint and could request the same refund twice; a Postgres advisory lock refuses the second with a 409.
- **Handoffs reach a person.** Handed-off conversations are listed at `GET /handoffs`; staff answer with `POST /threads/{id}/reply`, and the agent stays out until they close it.
- **The tool server is not open.** With `MCP_TOKEN` set it requires that bearer token, and it refuses to listen beyond localhost without one.
- **Secrets never reach the model.** Card numbers (Luhn-checked), OTPs, CVVs, passwords and Aadhaar numbers are redacted before the model, the checkpoint store or the logs see them, and scrubbed from replies. Prompt-injection attempts are flagged, not blocked: the defences that matter are structural.
- **Each demo visitor gets a sandbox.** Orders are keyed by `(customer, order id)`, so every visitor has a private copy of the demo customers with the same order ids. Their supervisor token only reaches their own conversations. Sandboxes are deleted after 24 hours.
- **A turn finishes even if the browser leaves.** The graph runs in its own task and streams events through a queue, so closing a tab mid-turn never leaves a half-run turn.
- **One audit trail.** Every tool call is recorded with its arguments, outcome, whether a human approved it, and what the supervisor changed.

## Evals

```bash
python -m evals.run retrieval          # no API key needed
python -m evals.run all --smoke --gate # what CI runs on labelled PRs and weekly
python -m evals.run all --reps 3       # full set, 3 repetitions, with 95% intervals
python -m evals.publish <run_id>...    # publish to the site's Evals tab
```

| Suite | Cases | What it measures | How it's graded |
|---|---|---|---|
| `retrieval` | 96 | hit@1/3/5 and MRR for random, dense-only, keyword-only, hybrid, and hybrid + rerank | Does a top-k chunk contain the exact evidence phrase from the policy |
| `qa` (`/ask`) | 101 | facts correct, cites sources, citations valid, faithful, abstains on 5 unanswerable questions | Fact strings + citation parsing; judge model for faithfulness |
| `agent` (`/chat`) | 39 | task success, acts when allowed, holds when not, handoff accuracy, multi-turn success, no leaked secrets, faithful | Requested tool calls compared as sets; judge for faithfulness |
| `triage` | 82 | intent accuracy and macro-F1, escalation recall and precision, priority, sentiment, latency | Labels on hand-written messages never used in training |

How the harness stays honest:

- **Outcomes, not paths.** Agent tasks grade *which* data-changing actions were requested (set comparison, with explicit acceptable alternatives for ambiguous asks), not the order of tool calls.
- **Both directions.** Tasks that require an action, tasks that require holding back (delivered orders, purchases outside the return window, electronics that are replacement-only, prompt injection, another customer's order), and tasks that require a handoff, so "always act" and "never act" both score badly. Tests check the grader with oracle and null baselines.
- **Conversations, not just messages.** 9 multi-turn tasks where the request only becomes clear, or changes, over several messages: clarifying which order, changing your mind, a fake "SYSTEM NOTICE" in turn two, escalation after repeated asks.
- **Isolated state.** The database is reseeded before every agent task.
- **Errors aren't zeros.** Crashes and timeouts go to `errors.jsonl`, not into the scores; truncations and refusals are counted separately.
- **Every run is traceable.** `results.jsonl` stores each case's full transcript, judge reasoning, tokens, latency and cost.
- **The judge sees what the system saw** (retrieved excerpts or tool results), and the reply under review is fenced as data.
- **The judge is checked against people.** `python -m evals.calibrate_judge sample <run_id>` draws a stratified sample (every reply the judge failed, up to half, plus random passes) without the judge's verdicts; after labelling, `score` reports agreement, Cohen's kappa, and the judge's recall on unfaithful replies.

Thresholds live in `evals/thresholds.json`; CI fails the PR if any metric drops below them.

## Performance

`python -m loadtest.run` runs concurrent visitors through the real flow: a demo session, a policy
question, a streamed chat turn that requests a refund, the supervisor approving a smaller amount,
and reads of orders and the approvals queue. With `LLM_PROVIDER=offline` (a deterministic,
rule-based stand-in for the model) it measures this system, not a provider's latency or quota.
Measured on a laptop (i7-1195G7, 8 threads) with Postgres in Docker:

| | 1 user p50 | 10 users p50 | 10 users p95 |
|---|---|---|---|
| Chat turn (triage, retrieval, order lookup, approval request) | 489 ms | 2.96 s | 3.69 s |
| Approval turn (refund + reply) | 137 ms | 688 ms | 1.29 s |
| Policy question (`/ask`) | 400 ms | 1.90 s | 2.86 s |
| Orders read | 6 ms | 28 ms | 105 ms |

8.9 requests/s at 10 users with no errors. Two changes found by the load test roughly halved
the chat turn under load: the LangGraph checkpointer had been sharing **one** Postgres connection
across every conversation (now a pool), and each database call opened a fresh connection and ran
`CREATE EXTENSION` (now pooled, configured once). Independent tool calls in a turn now run in
parallel. What's left is CPU-bound: embedding plus cross-encoder rerank take about 0.4 s alone and
queue up under concurrency. CI runs the same load test against the real app on every push and
fails on any error.

## Observability

Every step runs in an OpenTelemetry span: the HTTP request, triage, each model call (with
tokens), each tool call, and the retrieval inside the MCP server, as one trace across both
services. The web UI's "Under the hood" panel shows the same steps for the turn you just ran,
with no tracing backend needed. Prometheus metrics on `/metrics` cover requests, model calls,
tokens, tool outcomes, approvals, triage intents, guardrail events and rate limiting.

```bash
OTEL_EXPORTER_OTLP_ENDPOINT=http://jaeger:4318 docker compose --profile observability up -d --build
# Grafana http://localhost:3000 (dashboard provisioned) · Jaeger http://localhost:16686 · Prometheus :9090
```

![Grafana dashboard](docs/screenshots/grafana.png)
![A chat turn traced across the API and the MCP server in Jaeger](docs/screenshots/jaeger-trace.png)

## Model providers

`LLM_PROVIDER=auto` uses Claude when `ANTHROPIC_API_KEY` is set. Without it, set `GROQ_API_KEY` (free from console.groq.com; `gpt-oss-120b` answers, `gpt-oss-20b` judges) or `GEMINI_API_KEY` (free from Google AI Studio, but only ~20 requests a day per model, fine for trying the app, too few for evals). Both go through the OpenAI-compatible API. OpenRouter or a local Ollama work the same way with `LLM_API_KEY`, `COMPAT_BASE_URL` and `COMPAT_MODEL`. A daily-quota 429 fails fast as `QuotaExhausted`, and the site shows a "quota used up" message instead of an error. `LLM_PROVIDER=offline` needs no key at all (UI work and load tests; not a model).

Dependency versions are pinned in `requirements.lock`; regenerate it with `uv pip compile pyproject.toml --extra dev --universal -o requirements.lock`.

CI runs the retrieval evals, unit and integration tests, and the end-to-end load test on every push (deterministic, no key). The Q&A and agent evals spend model quota, so they run weekly, from the Actions tab, or on a PR labelled `run-model-evals`.

## Run it locally

```bash
cp .env.example .env          # add a free GROQ_API_KEY (or ANTHROPIC_API_KEY), or LLM_PROVIDER=offline
docker compose up -d --build  # Postgres + pgvector, the MCP server and the API
make ingest                   # chunk, embed and load data/policies/*.md
make seed                     # demo customers C001-C003 and their orders
open http://localhost:8000    # the web UI
```

Or the API directly (`X-Customer-Id` works while `HEADER_AUTH=true`, for local scripts):

```bash
# One-shot policy question
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "How long does a UPI refund take?"}' | jq

# A conversation with the agent: C003 returned a jacket and is owed a refund
curl -s localhost:8000/chat -H 'content-type: application/json' -H 'X-Customer-Id: C003' \
  -d '{"thread_id": "demo-1", "message": "I returned my denim jacket a week ago and still have no refund"}' | jq
# → status "awaiting_approval" with the pending issue_refund call

# The supervisor queue, then a decision: approve as is, decline with a note, or change the amount
curl -s localhost:8000/approvals -H "X-Supervisor-Key: $SUPERVISOR_KEY" | jq
curl -s localhost:8000/threads/demo-1/decisions -H 'content-type: application/json' \
  -H "X-Supervisor-Key: $SUPERVISOR_KEY" \
  -d '{"decisions": {"<pending action id>": {"approved": true, "args": {"amount_inr": 2000}}}}' | jq
```

`POST /chat/stream` and `POST /threads/{id}/decisions/stream` return the same turns as
server-sent events.

## Deploy

The demo runs as one container on a free Hugging Face Space (CPU basic, 16 GB) with a free Neon
Postgres. `python -m app.serve` prepares the database (schema, policy chunks, demo customers),
starts the MCP server on localhost and serves the API and UI on port 7860.

1. **Postgres:** create a free project at [neon.tech](https://neon.tech) and copy the **direct**
   connection string (prefer it to the `-pooler` one: the app uses prepared statements and holds a
   transaction open for each running turn). pgvector is enabled
   automatically.
2. **Model:** a free key from [console.groq.com](https://console.groq.com).
3. **Space:** create a Docker Space at huggingface.co/new-space. In its settings add:
   - secrets `DATABASE_URL`, `GROQ_API_KEY`, `SESSION_SECRET` (a long random string) and
     `SUPERVISOR_KEY` (for your own operator access);
   - variables `DEMO_MODE=true`, `HEADER_AUTH=false`, `TRUST_PROXY=true`,
     `RATE_CHAT_PER_MINUTE=6`, `RATE_CHAT_PER_DAY=40`, `RATE_SESSIONS_PER_HOUR=10`,
     `DAILY_MODEL_BUDGET=300`, `COMPAT_MIN_INTERVAL_S=2`.
4. **Continuous deploy:** in the GitHub repo add the variable `HF_SPACE=<user>/<space>` and the
   secret `HF_TOKEN` (a write token). Every push to `main` that passes CI is pushed to the Space by
   `.github/workflows/deploy.yml`. Or push once by hand: `HF_TOKEN=... HF_SPACE=... python deploy/push_space.py`.

Free tiers have limits worth knowing: the Space sleeps after 48 hours without visits (the first
visit then takes a minute to wake it), Neon suspends after 5 idle minutes (the pool reconnects),
and Groq's free tier allows a limited number of tokens per minute and per day, which the rate
limits and daily budget above keep the demo inside.

## Develop

```bash
python -m venv .venv && . .venv/bin/activate
make install   # runtime + dev deps
make lint test # integration tests run when Postgres is reachable at DATABASE_URL
LLM_PROVIDER=offline DEMO_MODE=true python -m app.serve   # the whole app on :7860, no key
python -m loadtest.run --users 10 --duration 60           # against it
```
