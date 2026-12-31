"""Postgres + pgvector access. Plain SQL keeps the retrieval logic visible."""

import atexit
from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache

import psycopg
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool

from app.config import get_settings


def schema_sql(dim: int) -> str:
    return f"""
    CREATE EXTENSION IF NOT EXISTS vector;
    CREATE TABLE IF NOT EXISTS chunks (
        id          BIGSERIAL PRIMARY KEY,
        doc_id      TEXT NOT NULL,
        chunk_index INT  NOT NULL,
        heading     TEXT NOT NULL DEFAULT '',
        content     TEXT NOT NULL,
        embedding   vector({dim}) NOT NULL,
        tsv         tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
        UNIQUE (doc_id, chunk_index)
    );
    CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
        ON chunks USING hnsw (embedding vector_cosine_ops);
    CREATE TABLE IF NOT EXISTS ingest_meta (embed_model TEXT NOT NULL);
    CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON chunks USING gin (tsv);
    """


def _configure(conn: psycopg.Connection) -> None:
    """Runs once per pooled connection: make the vector type known to psycopg."""
    try:
        register_vector(conn)
    except psycopg.ProgrammingError:  # brand-new database: the extension isn't there yet
        conn.rollback()
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        conn.commit()
        register_vector(conn)
    conn.commit()


@lru_cache
def pool() -> ConnectionPool:
    """One pool per process. Opening a connection per request costs a TCP + TLS + auth round
    trip (tens of milliseconds to a hosted Postgres) and caps throughput."""
    s = get_settings()
    p = ConnectionPool(
        s.database_url,
        min_size=1,
        max_size=s.db_pool_size,
        configure=_configure,
        check=ConnectionPool.check_connection,  # survive a serverless Postgres dropping idle links
        open=False,
    )
    try:
        p.open(wait=True, timeout=30)
    except Exception:
        # Otherwise its workers keep reconnecting in the background, and lru_cache builds a
        # fresh pool on the next call: each failed attempt would leak one more noisy pool.
        p.close()
        raise
    atexit.register(p.close)
    return p


@contextmanager
def connect() -> Iterator[psycopg.Connection]:
    """A pooled connection in a transaction: committed on success, rolled back on error."""
    with pool().connection() as conn:
        yield conn


def init_schema(conn: psycopg.Connection) -> None:
    conn.execute(schema_sql(get_settings().embed_dim))
