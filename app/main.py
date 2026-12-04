import logging
import secrets
import time
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from app import db, llm, retrieval
from app.agent import service
from app.config import get_settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("support_copilot")


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with AsyncExitStack() as stack:
        try:
            app.state.graph = await service.open_agent(stack)
        except Exception:  # keep /ask and health checks up even if the tool server is down
            log.exception("agent unavailable: could not connect to MCP server or checkpointer")
            app.state.graph = None
        yield


app = FastAPI(title="Support Copilot", version="0.2.0", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)


class Source(BaseModel):
    id: str
    heading: str
    score: float
    snippet: str


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]
    latency_ms: int
    input_tokens: int
    output_tokens: int


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/ready")
def ready() -> dict[str, str]:
    try:
        with db.connect() as conn:
            conn.execute("SELECT 1")
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(503, "database unavailable") from exc
    return {"status": "ready"}


def _search(question: str) -> list[retrieval.Hit]:
    with db.connect() as conn:
        return retrieval.search(conn, question)


@app.post("/ask", response_model=AskResponse)
async def ask(req: AskRequest) -> AskResponse:
    start = time.perf_counter()
    hits = await run_in_threadpool(_search, req.question)
    result = await llm.answer(req.question, hits)
    latency_ms = int((time.perf_counter() - start) * 1000)
    log.info(
        "ask latency_ms=%d hits=%s in_tokens=%d out_tokens=%d stop=%s",
        latency_ms,
        [h.citation for h in hits],
        result.input_tokens,
        result.output_tokens,
        result.stop_reason,
    )
    return AskResponse(
        answer=result.text,
        sources=[
            Source(
                id=h.citation, heading=h.heading, score=round(h.score, 4), snippet=h.content[:200]
            )
            for h in hits
        ],
        latency_ms=latency_ms,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
    )


# --- Agent: conversations with tools and human approval ---------------------------------


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    thread_id: str | None = Field(default=None, max_length=100)


class Decision(BaseModel):
    approved: bool
    note: str = Field(default="", max_length=500)


class DecisionRequest(BaseModel):
    decisions: dict[str, Decision]


class PendingAction(BaseModel):
    id: str
    tool: str
    args: dict


class ThreadResponse(BaseModel):
    thread_id: str
    status: Literal["completed", "awaiting_approval", "handed_off", "running"]
    reply: str | None
    pending_actions: list[PendingAction]
    triage: dict | None
    actions: list[dict]


def get_graph(request: Request):
    graph = getattr(request.app.state, "graph", None)
    if graph is None:
        raise HTTPException(503, "agent unavailable")
    return graph


def customer_id(x_customer_id: str = Header(min_length=1, max_length=50)) -> str:
    # Demo auth: a real deployment derives this from the session token, never from the client.
    return x_customer_id


def require_supervisor(x_supervisor_key: str = Header(default="")) -> None:
    expected = get_settings().supervisor_key
    if not expected or not secrets.compare_digest(x_supervisor_key, expected):
        raise HTTPException(403, "supervisor key required")


Graph = Annotated[Any, Depends(get_graph)]
CustomerId = Annotated[str, Depends(customer_id)]


async def _run(coro):
    try:
        return await coro
    except service.ThreadError as exc:
        raise HTTPException(exc.status_code, exc.detail) from exc


@app.post("/chat", response_model=ThreadResponse)
async def chat(req: ChatRequest, graph: Graph, cid: CustomerId):
    result = await _run(service.chat(graph, cid, req.message, req.thread_id))
    log.info(
        "chat thread=%s status=%s actions=%s",
        result["thread_id"],
        result["status"],
        [a["tool"] for a in result["actions"]],
    )
    return result


@app.get(
    "/threads/{thread_id}",
    response_model=ThreadResponse,
    dependencies=[Depends(require_supervisor)],
)
async def get_thread(thread_id: str, graph: Graph):
    return await _run(service.get_thread(graph, thread_id))


@app.post(
    "/threads/{thread_id}/decisions",
    response_model=ThreadResponse,
    dependencies=[Depends(require_supervisor)],
)
async def decide(thread_id: str, req: DecisionRequest, graph: Graph):
    decisions = {k: v.model_dump() for k, v in req.decisions.items()}
    result = await _run(service.decide(graph, thread_id, decisions))
    log.info("decision thread=%s decisions=%s status=%s", thread_id, decisions, result["status"])
    return result
