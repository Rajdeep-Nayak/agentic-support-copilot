from app.citations import citations, normalise


def test_canonical_form_unchanged():
    text = "UPI refunds take 3 days [refunds#2]."
    assert normalise(text) == text
    assert citations(text) == ["refunds#2"]


def test_variants_are_normalised():
    text = "A 【refunds#2】. B [Returns # 1, shipping#0]. C [payments#3; refunds#2]."
    assert normalise(text) == (
        "A [refunds#2]. B [returns#1][shipping#0]. C [payments#3][refunds#2]."
    )
    assert citations(text) == ["refunds#2", "returns#1", "shipping#0", "payments#3", "refunds#2"]


def test_non_citation_brackets_are_left_alone():
    text = "See [our FAQ](https://x) or [note] and [refunds#2, see above]."
    assert normalise(text) == text
    assert citations(text) == []
