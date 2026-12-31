"""Load policy docs into Postgres. Usage: python -m app.ingest"""

import logging
from pathlib import Path

from app import db, embeddings
from app.chunking import chunk_markdown
from app.config import get_settings

log = logging.getLogger(__name__)


def _stored(model: str) -> list[tuple] | None:
    """Every stored chunk, or None if they were embedded with another model."""
    with db.connect() as conn:
        db.init_schema(conn)
        row = conn.execute("SELECT embed_model FROM ingest_meta").fetchone()
        if not row or row[0] != model:
            return None
        return [
            tuple(r)
            for r in conn.execute(
                "SELECT doc_id, chunk_index, heading, content FROM chunks"
                " ORDER BY doc_id, chunk_index"
            )
        ]


def ingest(docs_dir: str | None = None, skip_unchanged: bool = False) -> int:
    """Make the stored chunks match the policy directory, deleted files included.

    skip_unchanged: leave them alone when their text and embedding model already match, so a
    restart doesn't re-embed everything."""
    s = get_settings()
    paths = sorted(Path(docs_dir or s.docs_dir).glob("*.md"))
    if not paths:  # a wrong directory must not empty the index
        raise FileNotFoundError(f"no policy documents in {docs_dir or s.docs_dir}")
    chunks = []
    for path in paths:
        text = path.read_text(encoding="utf-8")
        chunks += chunk_markdown(path.stem, text, s.chunk_size, s.chunk_overlap)
    if skip_unchanged:
        wanted = sorted((c.doc_id, c.chunk_index, c.heading, c.text) for c in chunks)
        if _stored(s.embed_model) == wanted:
            log.info("Policy chunks unchanged (%d), skipping embedding", len(chunks))
            return len(chunks)
    vectors = embeddings.embed_documents([c.text for c in chunks])
    with db.connect() as conn:
        db.init_schema(conn)
        # Re-ingest is idempotent: the directory is the source of truth.
        conn.execute("DELETE FROM chunks")
        conn.execute("DELETE FROM ingest_meta")
        conn.execute("INSERT INTO ingest_meta VALUES (%s)", (s.embed_model,))
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunks (doc_id, chunk_index, heading, content, embedding)"
                " VALUES (%s, %s, %s, %s, %s)",
                [
                    (c.doc_id, c.chunk_index, c.heading, c.text, v)
                    for c, v in zip(chunks, vectors, strict=True)
                ],
            )
    log.info("Ingested %d chunks from %d docs", len(chunks), len(paths))
    return len(chunks)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    ingest()
