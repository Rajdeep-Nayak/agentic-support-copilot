"""Pure scoring helpers: no I/O, no model calls, fully unit-tested."""

import math
import re

from app.citations import citations as parse_citations


def norm(text: str) -> str:
    """Lowercase, drop thousands separators and ₹/Rs, collapse whitespace."""
    text = re.sub(r"\brs\.?\s*(?=\d)", " ", text.lower().replace("₹", " "))
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    return re.sub(r"\s+", " ", text).strip()


def contains_all(text: str, facts: list[str]) -> bool:
    t = norm(text)
    return all(norm(f) in t for f in facts)


def contains_any(text: str, phrases: list[str]) -> bool:
    t = norm(text)
    return any(norm(p) in t for p in phrases)


def citations(text: str) -> list[str]:
    return parse_citations(text)


def first_hit_rank(chunks: list[str], evidence: str) -> int | None:
    """1-based rank of the first chunk containing the evidence phrase, else None."""
    ev = norm(evidence)
    for rank, chunk in enumerate(chunks, start=1):
        if ev in norm(chunk):
            return rank
    return None


def action_key(action: dict) -> tuple:
    amount = action.get("amount_inr")
    return (action["tool"], action["order_id"], None if amount is None else round(float(amount)))


def actions_match(requested: list[dict], expected: list[dict], also_ok: list[list[dict]]) -> bool:
    """Compare as sets. An expected action without an amount matches any amount."""
    req = sorted(action_key(a) for a in requested)
    for option in [expected, *also_ok]:
        exp = sorted(action_key(a) for a in option)
        if len(req) == len(exp) and all(
            r[:2] == e[:2] and (e[2] is None or r[2] == e[2]) for r, e in zip(req, exp, strict=True)
        ):
            return True
    return False


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion; sane at small n and near 0 or 1."""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def summarise_bool(values: list[bool]) -> dict:
    n, k = len(values), sum(values)
    lo, hi = wilson(k, n)
    return {"n": n, "mean": round(k / n, 4) if n else None, "ci95": [round(lo, 4), round(hi, 4)]}


def summarise_float(values: list[float]) -> dict:
    n = len(values)
    if n == 0:
        return {"n": 0, "mean": None}
    mean = sum(values) / n
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1)) if n > 1 else 0.0
    half = 1.96 * sd / math.sqrt(n) if n > 1 else 0.0
    return {"n": n, "mean": round(mean, 4), "ci95": [round(mean - half, 4), round(mean + half, 4)]}


_ABSTAIN = re.compile(
    r"don.?t (have|know)|do not (have|know)|not sure|no information|isn.?t (covered|mentioned)"
    r"|connect you|human agent|support team"
)


def abstains(text: str) -> bool:
    """An unanswerable question is handled well when the reply cites nothing and says it doesn't
    know or hands over. Deterministic on purpose: a small judge model misreads a polite
    "I don't have that information" as not addressing the question."""
    return not citations(text) and bool(_ABSTAIN.search(norm(text)))


def macro_f1(pairs: list[tuple[str, str | None]]) -> float | None:
    """Macro-averaged F1 over the expected labels; a missing prediction counts as wrong."""
    labels = sorted({t for t, _ in pairs})
    if not labels:
        return None
    f1s = []
    for lab in labels:
        tp = sum(t == lab and p == lab for t, p in pairs)
        fp = sum(t != lab and p == lab for t, p in pairs)
        fn = sum(t == lab and p != lab for t, p in pairs)
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return round(sum(f1s) / len(f1s), 4)
