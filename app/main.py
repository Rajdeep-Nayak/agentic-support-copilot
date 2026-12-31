import asyncio
import json
import logging
import secrets
import time
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from app import auth, db, guardrails, llm, retrieval, telemetry
from app.agent import service
from app.auth import Principal
from app.citations import drop_unknown
from app.config import get_settings
from app.ops import store
from app.providers import QuotaExhausted
from app.ratelimit import Limited, RateLimiter, Rule

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("support_copilot")
WEB_DIR = Path(__file__).parent / "web"


@asynccontextmanager
async def lifespan(app: FastAPI):
    telemetry.setup_tracing()
    app.state.graph = None
    stop = asyncio.Event()
    task = asyncio.create_task(_keep_agent(app, stop))
    try:
        yield
    finally:
        stop.set()
        await asyncio.wait_for(task, timeout=10)


async def _keep_agent(app: FastAPI, stop: asyncio.Event) -> None:
    """Connect the agent (MCP server, checkpointer) in the background, retrying with backoff,
    so /ask and health checks serve at once and the agent comes up whenever the tool server
    does: started together, the API is often ready first. The resources are opened and closed
    in this one task, as the MCP client's task groups require."""
    delay = 1.0
    while not stop.is_set():
        try:
            async with AsyncExitStack() as stack:
                app.state.graph = await service.open_agent(stack)
                log.info("agent ready")
                await _sweep_until(app.state.graph, stop)
                app.state.graph = None
                return
        except Exception as exc:  # noqa: BLE001
            app.state.graph = None
            log.warning(
                "agent not ready (%s: %s); retrying in %.0fs", type(exc).__name__, exc, delay
            )
        try:
            await asyncio.wait_for(stop.wait(), timeout=delay)
        except TimeoutError:
            pass
        delay = min(delay * 2, 30)


async def _sweep_until(graph: Any, stop: asyncio.Event, every_s: float = 3600) -> None:
    while not stop.is_set():
        try:
            if swept := await service.sweep(graph):
                log.info("deleted %d expired demo conversations", swept)
        except Exception:  # noqa: BLE001
            log.exception("sandbox sweep failed")
        try:
            await asyncio.wait_for(stop.wait(), timeout=every_s)
        except TimeoutError:
            pass


app = FastAPI(title="Support Copilot", version="0.5.0", lifespan=lifespan)
limiter = RateLimiter()

QUOTA_MESSAGE = "The demo's model quota is used up for now. Please try again later."


@app.middleware("http")
async def observe(request: Request, call_next):
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        route = request.scope.get("route")
        path = getattr(route, "path", None) or "static"
        telemetry.HTTP_SECONDS.labels(path, request.method, str(status)).observe(
            time.perf_counter() - start
        )


@app.exception_handler(Limited)
async def on_limited(request: Request, exc: Limited):
    telemetry.RATE_LIMITED.labels(exc.scope).inc()
    return JSONResponse(
        {"detail": exc.message}, status_code=429, headers={"Retry-After": str(exc.retry_after_s)}
    )


@app.exception_handler(QuotaExhausted)
async def on_quota(request: Request, exc: QuotaExhausted):
    log.warning("model quota exhausted: %s", exc)
    return JSONResponse({"detail": QUOTA_MESSAGE}, status_code=503)


# --- Identity and limits -------------------------------------------------------------------


def client_ip(request: Request) -> str:
    if get_settings().trust_proxy:
        # Each proxy appends the address it saw, so count from the right: anything further
        # left was sent by the client and can be made up.
        forwarded = [p.strip() for p in request.headers.get("x-forwarded-for", "").split(",")]
        forwarded = [p for p in forwarded if p]
        if forwarded:
            return forwarded[-min(max(get_settings().trusted_proxy_hops, 1), len(forwarded))]
    return request.client.host if request.client else "unknown"


def model_budget(request: Request) -> None:
    """Rate limits for endpoints that call the model."""
    s = get_settings()
    limiter.check(
        client_ip(request),
        [
            Rule("chat_minute", s.rate_chat_per_minute, 60),
            Rule("chat_day", s.rate_chat_per_day, 86400),
        ],
    )
    limiter.spend_budget(s.daily_model_budget)


def _bearer(authorization: str) -> Principal | None:
    if not authorization.lower().startswith("bearer "):
        return None
    try:
        return auth.verify(authorization[7:].strip())
    except auth.InvalidToken as exc:
        raise HTTPException(401, "Session expired or invalid. Start a new session.") from exc


def customer_id(
    authorization: str = Header(default=""),
    x_customer_id: str | None = Header(default=None, max_length=50),
) -> str:
    principal = _bearer(authorization)
    if principal is not None:
        if principal.role != "customer":
            raise HTTPException(403, "customer session required")
        return principal.subject
    if get_settings().header_auth and x_customer_id:
        return x_customer_id  # development only: HEADER_AUTH=false in any deployment
    raise HTTPException(401, "customer session required")


def supervisor(
    authorization: str = Header(default=""), x_supervisor_key: str = Header(default="")
) -> Principal:
    expected = get_settings().supervisor_key
    if expected and x_supervisor_key and secrets.compare_digest(x_supervisor_key, expected):
        return Principal("supervisor", "operator")
    principal = _bearer(authorization)
    if principal is not None and principal.role == "supervisor":
        return principal
    raise HTTPException(403, "supervisor key required")


def get_graph(request: Request):
    graph = getattr(request.app.state, "graph", None)
    if graph is None:
        raise HTTPException(503, "agent unavailable")
    return graph


Graph = Annotated[Any, Depends(get_graph)]
CustomerId = Annotated[str, Depends(customer_id)]
Supervisor = Annotated[Principal, Depends(supervisor)]


# --- Health and metrics ----------------------------------------------------------------------


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/ready")
def ready(request: Request) -> dict[str, str]:
    try:
        with db.connect() as conn:
            conn.execute("SELECT 1")
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(503, "database unavailable") from exc
    agent = "ready" if getattr(request.app.state, "graph", None) else "unavailable"
    return {"status": "ready", "agent": agent}


@app.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


# --- /ask: one-shot grounded policy answers --------------------------------------------------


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
    trace: list[dict] = []


def _search(question: str) -> list[retrieval.Hit]:
    with db.connect() as conn:
        return retrieval.search(conn, question)


def customer_budget(request: Request, _: CustomerId) -> None:
    model_budget(request)  # only after the caller is known to be a customer


def supervisor_budget(request: Request, _: Supervisor) -> None:
    model_budget(request)


@app.post("/ask", response_model=AskResponse, dependencies=[Depends(model_budget)])
async def ask(req: AskRequest) -> AskResponse:
    start = time.perf_counter()
    checked = guardrails.check_input(req.question)
    for kind in checked.redacted:
        telemetry.GUARDRAIL.labels(f"input_{kind}").inc()
    if checked.injection:
        telemetry.GUARDRAIL.labels("injection_flag").inc()
        log.warning("possible prompt injection on /ask")
    question = checked.text
    with telemetry.collect_steps() as steps:
        hits = await run_in_threadpool(_search, question)
        result = await llm.answer(question, hits)
    latency_ms = int((time.perf_counter() - start) * 1000)
    reply, removed = drop_unknown(result.text, {h.citation for h in hits})
    if removed:
        telemetry.GUARDRAIL.labels("citation_removed").inc(len(removed))
    log.info(
        "ask latency_ms=%d hits=%s in_tokens=%d out_tokens=%d stop=%s",
        latency_ms,
        [h.citation for h in hits],
        result.input_tokens,
        result.output_tokens,
        result.stop_reason,
    )
    return AskResponse(
        answer=reply,
        sources=[
            Source(
                id=h.citation, heading=h.heading, score=round(h.score, 4), snippet=h.content[:200]
            )
            for h in hits
        ],
        latency_ms=latency_ms,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        trace=steps,
    )


# --- Public demo sessions --------------------------------------------------------------------


@app.get("/demo/config")
def demo_config() -> dict:
    return {"demo_mode": get_settings().demo_mode}


@app.post("/demo/session")
def demo_session(request: Request) -> dict:
    """Give this visitor a private copy of the demo customers and tokens to act as each of
    them, plus a supervisor token that only reaches their own conversations."""
    s = get_settings()
    if not s.demo_mode:
        raise HTTPException(404, "demo sessions are disabled")
    limiter.check(client_ip(request), [Rule("sessions_hour", s.rate_sessions_per_hour, 3600)])
    sandbox = secrets.token_hex(5)
    with db.connect() as conn:
        purged = store.purge_sandboxes(conn, s.sandbox_ttl_hours)
        store.seed(conn, sandbox=sandbox)
        customers = store.list_customers(conn, sandbox)
    if purged:
        log.info("purged %d expired demo customers", purged)
    return {
        "sandbox": sandbox,
        "expires_in_s": int(s.session_ttl_hours * 3600),
        "customers": [
            {
                "id": c["id"],
                "name": c["name"],
                "is_plus": c["is_plus"],
                "token": auth.issue(Principal("customer", c["customer_id"])),
            }
            for c in customers
        ],
        "supervisor_token": auth.issue(Principal("supervisor", "demo", sandbox)),
    }


@app.get("/me/orders")
def my_orders(cid: CustomerId) -> list[dict]:
    with db.connect() as conn:
        return store.list_orders(conn, cid)


# --- Agent: conversations with tools and human approval ---------------------------------


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    thread_id: str | None = Field(default=None, max_length=100, pattern=r"^[\w.:-]+$")


class Decision(BaseModel):
    approved: bool
    note: str = Field(default="", max_length=500)
    args: dict[str, Any] | None = Field(
        default=None, description="Approve with changes, e.g. a smaller amount_inr."
    )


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
    trace: list[dict] = []
    messages: list[dict] | None = None


def _public_error(exc: BaseException) -> str:
    if isinstance(exc, QuotaExhausted):
        return QUOTA_MESSAGE
    return "Something went wrong while working on this. Please try again."


async def _sse(events: AsyncIterator[tuple[str, dict]]) -> AsyncIterator[str]:
    async for name, data in events:
        if name == "error":
            log.error("turn failed", exc_info=data["exception"])
            data = {"message": _public_error(data["exception"])}
        elif name == "done":
            data = ThreadResponse(**data).model_dump()
        elif name == "started":
            continue
        yield f"event: {name}\ndata: {json.dumps(data, default=str, ensure_ascii=False)}\n\n"


def _stream(events: AsyncIterator[tuple[str, dict]]) -> StreamingResponse:
    return StreamingResponse(
        _sse(events),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


async def _call(coro):
    try:
        return await coro
    except service.ThreadError as exc:
        raise HTTPException(exc.status_code, exc.detail) from exc


@app.post("/chat", response_model=ThreadResponse, dependencies=[Depends(customer_budget)])
async def chat(req: ChatRequest, graph: Graph, cid: CustomerId):
    result = await _call(service.chat(graph, cid, req.message, req.thread_id))
    log.info(
        "chat thread=%s status=%s actions=%s",
        result["thread_id"],
        result["status"],
        [a["tool"] for a in result["actions"]],
    )
    return result


@app.post("/chat/stream", dependencies=[Depends(customer_budget)])
async def chat_stream(req: ChatRequest, graph: Graph, cid: CustomerId):
    """The same turn as /chat, as server-sent events: thread, guardrail, triage, tool_calls,
    tool_results, awaiting_approval, handoff, reply, then done (or error)."""
    return _stream(await _call(service.chat_events(graph, cid, req.message, req.thread_id)))


@app.get("/me/threads/{thread_id}", response_model=ThreadResponse)
async def my_thread(thread_id: str, graph: Graph, cid: CustomerId):
    summary = await _call(service.get_thread(graph, thread_id))
    if summary["customer_id"] != cid:
        raise HTTPException(404, "Conversation not found.")
    return summary


async def _thread_for(graph: Any, thread_id: str, who: Principal) -> dict:
    summary = await _call(service.get_thread(graph, thread_id))
    if not who.can_see(summary["customer_id"]):
        raise HTTPException(404, "Conversation not found.")
    return summary


@app.get("/approvals")
async def approvals(who: Supervisor) -> list[dict]:
    """Conversations waiting for a supervisor, oldest first."""
    return await _queue(who, "awaiting_approval")


async def _queue(who: Principal, status: str) -> list[dict]:
    rows = await service.coordination.registry.awaiting(
        who.sandbox, scoped=who.sandbox is not None, status=status
    )
    for r in rows:
        r["customer"] = (r.pop("customer_id") or "").split(":", 1)[-1]
    return rows


@app.get("/handoffs")
async def handoffs(who: Supervisor) -> list[dict]:
    """Conversations handed to a person, oldest first."""
    return await _queue(who, "handed_off")


class StaffReply(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    resolve: bool = Field(default=False, description="Hand the conversation back to the agent.")


@app.post("/threads/{thread_id}/reply", response_model=ThreadResponse)
async def staff_reply(thread_id: str, req: StaffReply, graph: Graph, who: Supervisor):
    await _thread_for(graph, thread_id, who)
    return await _call(service.reply(graph, thread_id, req.message, req.resolve))


@app.get("/threads/{thread_id}", response_model=ThreadResponse)
async def get_thread(thread_id: str, graph: Graph, who: Supervisor):
    return await _thread_for(graph, thread_id, who)


@app.post(
    "/threads/{thread_id}/decisions",
    response_model=ThreadResponse,
    dependencies=[Depends(supervisor_budget)],
)
async def decide(thread_id: str, req: DecisionRequest, graph: Graph, who: Supervisor):
    await _thread_for(graph, thread_id, who)
    decisions = {k: v.model_dump(exclude_none=True) for k, v in req.decisions.items()}
    result = await _call(service.decide(graph, thread_id, decisions))
    log.info("decision thread=%s decisions=%s status=%s", thread_id, decisions, result["status"])
    return result


@app.post("/threads/{thread_id}/decisions/stream", dependencies=[Depends(supervisor_budget)])
async def decide_stream(thread_id: str, req: DecisionRequest, graph: Graph, who: Supervisor):
    await _thread_for(graph, thread_id, who)
    decisions = {k: v.model_dump(exclude_none=True) for k, v in req.decisions.items()}
    return _stream(await _call(service.decide_events(graph, thread_id, decisions)))


# The web UI. Mounted last so every API route above takes precedence.
if WEB_DIR.is_dir():
    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
