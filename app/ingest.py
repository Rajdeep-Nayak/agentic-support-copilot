"""Load policy docs into Postgres. Usage: python -m app.ingest"""

import logging
from pathlib import Path

from app import db, embeddings
from app.chunking import chunk_markdown
from app.config import get_settings

log = logging.getLogger(__name__)


def ingest(docs_dir: str | None = None) -> int:
    s = get_settings()
    paths = sorted(Path(docs_dir or s.docs_dir).glob("*.md"))
    chunks = []
    for path in paths:
        text = path.read_text(encoding="utf-8")
        chunks += chunk_markdown(path.stem, text, s.chunk_size, s.chunk_overlap)
    vectors = embeddings.embed_documents([c.text for c in chunks])
    with db.connect() as conn:
        db.init_schema(conn)
        # Re-ingest is idempotent: replace every chunk of the docs we loaded.
        conn.execute("DELETE FROM chunks WHERE doc_id = ANY(%s)", ([p.stem for p in paths],))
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
