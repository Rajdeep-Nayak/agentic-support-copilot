"""Postgres + pgvector access. Plain SQL keeps the retrieval logic visible."""

from collections.abc import Iterator
from contextlib import contextmanager

import psycopg
from pgvector.psycopg import register_vector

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
    CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON chunks USING gin (tsv);
    """


@contextmanager
def connect() -> Iterator[psycopg.Connection]:
    conn = psycopg.connect(get_settings().database_url, autocommit=False)
    try:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(conn)
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_schema(conn: psycopg.Connection) -> None:
    conn.execute(schema_sql(get_settings().embed_dim))
