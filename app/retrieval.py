"""Hybrid retrieval: dense (pgvector) + sparse (Postgres full-text), fused with RRF,
then optionally reranked with a cross-encoder."""

from dataclasses import dataclass

import psycopg

from app import embeddings
from app.config import get_settings
from app.telemetry import RETRIEVAL_SECONDS, span


@dataclass
class Hit:
    id: int
    doc_id: str
    chunk_index: int
    heading: str
    content: str
    score: float = 0.0

    @property
    def citation(self) -> str:
        return f"{self.doc_id}#{self.chunk_index}"


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    """Combine ranked id lists. Each id scores sum(1 / (k + rank)) over the lists it is in."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item_id in enumerate(ranking, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank)
    return scores


_COLUMNS = "id, doc_id, chunk_index, heading, content"


def _dense(conn: psycopg.Connection, query: str, n: int) -> list[Hit]:
    vec = embeddings.embed_query(query)
    rows = conn.execute(
        f"SELECT {_COLUMNS} FROM chunks ORDER BY embedding <=> %s LIMIT %s", (vec, n)
    ).fetchall()
    return [Hit(*r) for r in rows]


# Customer questions are natural language, so match ANY stemmed, non-stopword term and let
# ranking reward chunks that match more of them. (websearch_to_tsquery ANDs every term, which
# matched almost nothing: the retrieval eval measured 10% hit@5 for keyword search with it.)
_OR_QUERY = """to_tsquery('english', coalesce(nullif(array_to_string(
    tsvector_to_array(to_tsvector('english', %s)), ' | '), ''), 'xxnomatchxx'))"""


def _sparse(conn: psycopg.Connection, query: str, n: int) -> list[Hit]:
    rows = conn.execute(
        f"""SELECT {_COLUMNS} FROM chunks, {_OR_QUERY} q
            WHERE tsv @@ q ORDER BY ts_rank_cd(tsv, q, 1) DESC LIMIT %s""",
        (query, n),
    ).fetchall()
    return [Hit(*r) for r in rows]


def search(conn: psycopg.Connection, query: str, top_k: int | None = None) -> list[Hit]:
    with RETRIEVAL_SECONDS.time(), span("retrieval.search") as rec:
        hits = _search(conn, query, top_k)
        rec["hits"] = ",".join(h.citation for h in hits)
        return hits


def _search(conn: psycopg.Connection, query: str, top_k: int | None) -> list[Hit]:
    s = get_settings()
    top_k = top_k or s.top_k
    dense, sparse = _dense(conn, query, s.candidates_k), _sparse(conn, query, s.candidates_k)

    by_id = {h.id: h for h in dense + sparse}
    fused = reciprocal_rank_fusion([[h.id for h in dense], [h.id for h in sparse]])
    candidates = sorted(by_id.values(), key=lambda h: fused[h.id], reverse=True)
    for h in candidates:
        h.score = fused[h.id]

    if s.rerank_enabled and candidates:
        pool = candidates[: max(top_k * 3, s.rerank_pool)]
        for h, score in zip(pool, embeddings.rerank(query, [h.content for h in pool]), strict=True):
            h.score = float(score)
        candidates = sorted(pool, key=lambda h: h.score, reverse=True)

    return candidates[:top_k]
