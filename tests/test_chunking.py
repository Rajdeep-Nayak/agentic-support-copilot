from app.chunking import chunk_markdown

DOC = """# Refund Policy
Intro paragraph.

## Timelines
UPI refunds take 2 to 3 days.

## Limits
Agents approve up to 5000.
"""


def test_splits_on_headings_and_prefixes_doc_title_and_section():
    chunks = chunk_markdown("refunds", DOC)
    assert [c.heading for c in chunks] == ["Refund Policy", "Timelines", "Limits"]
    assert chunks[0].text.startswith("Refund Policy\nIntro")  # title isn't repeated
    assert chunks[1].text.startswith("Refund Policy > Timelines\n")
    assert [c.chunk_index for c in chunks] == [0, 1, 2]


def test_long_sections_are_windowed_with_overlap():
    body = " ".join(f"Sentence number {i}." for i in range(200))
    chunks = chunk_markdown("long", f"# H\n{body}", size=300, overlap=50)
    assert len(chunks) > 1
    assert all(len(c.text) <= 300 + len("H\n") for c in chunks)
    # Consecutive chunks share some text because of the overlap.
    assert chunks[0].text[-20:].split()[-1] in chunks[1].text


def test_empty_doc_gives_no_chunks():
    assert chunk_markdown("empty", "") == []
