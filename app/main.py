import logging
import time

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app import db, llm, retrieval

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("support_copilot")

app = FastAPI(title="Support Copilot", version="0.1.0")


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


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    start = time.perf_counter()
    with db.connect() as conn:
        hits = retrieval.search(conn, req.question)
    result = llm.answer(req.question, hits)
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
