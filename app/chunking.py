"""Split markdown policy docs into overlapping, heading-aware chunks."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    chunk_index: int
    heading: str
    text: str


def _sections(markdown: str) -> list[tuple[str, str]]:
    """Return (heading, body) pairs, splitting on '#'-style headings."""
    sections: list[tuple[str, str]] = []
    heading, lines = "", []
    for line in markdown.splitlines():
        if line.startswith("#"):
            if any(ln.strip() for ln in lines):
                sections.append((heading, "\n".join(lines).strip()))
            heading, lines = line.lstrip("#").strip(), []
        else:
            lines.append(line)
    if any(ln.strip() for ln in lines):
        sections.append((heading, "\n".join(lines).strip()))
    return sections


def _window(text: str, size: int, overlap: int) -> list[str]:
    if len(text) <= size:
        return [text]
    pieces, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):  # prefer to break on a paragraph or sentence boundary
            cut = max(text.rfind("\n\n", start, end), text.rfind(". ", start, end))
            if cut > start + size // 2:
                end = cut + 1
        pieces.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [p for p in pieces if p]


def chunk_markdown(doc_id: str, markdown: str, size: int = 800, overlap: int = 120) -> list[Chunk]:
    chunks: list[Chunk] = []
    for heading, body in _sections(markdown):
        for piece in _window(body, size, overlap):
            # Prefix the heading so each chunk carries its own context for retrieval.
            text = f"{heading}\n{piece}" if heading else piece
            chunks.append(Chunk(doc_id, len(chunks), heading, text))
    return chunks
