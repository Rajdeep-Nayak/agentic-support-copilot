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


def _title(markdown: str) -> str:
    for line in markdown.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return ""


def chunk_markdown(doc_id: str, markdown: str, size: int = 800, overlap: int = 120) -> list[Chunk]:
    """Each chunk starts with "<doc title> > <section>", so a chunk read alone still says what
    it applies to: "Sale Events and Coupons > Returns on sale items" is about sale purchases,
    not returns in general. That matters once several docs cover overlapping topics."""
    title = _title(markdown)
    chunks: list[Chunk] = []
    for heading, body in _sections(markdown):
        context = " > ".join(x for x in (title, heading if heading != title else "") if x)
        for piece in _window(body, size, overlap):
            text = f"{context}\n{piece}" if context else piece
            chunks.append(Chunk(doc_id, len(chunks), heading, text))
    return chunks
