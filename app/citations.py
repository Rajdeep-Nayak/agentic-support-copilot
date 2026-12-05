"""Parse and normalise [doc#chunk] citations in model output.

Models drift from the requested format: gpt-oss writes 【refunds#2】 (its browsing-citation
habit), others group ids ([refunds#2, returns#1]), add spaces ([refunds # 2]) or change case.
normalise() rewrites every variant to the canonical one-id-per-bracket form, so the reply the
customer sees is consistent and the evals grade what is shown, not the raw text.
"""

import re

_GROUP = re.compile(r"[\[【]([^\[\]【】\n]{1,200})[\]】]")
_ID = re.compile(r"^\s*([A-Za-z0-9_-]+)\s*#\s*(\d+)\s*$")


def _ids(group: str) -> list[str] | None:
    parts = [p for p in re.split(r"[,;]|\band\b", group) if p.strip()]
    found = [_ID.match(p) for p in parts]
    if not found or not all(found):
        return None  # not a citation group, e.g. "[note]" or a markdown link label
    return [f"{m.group(1).lower()}#{int(m.group(2))}" for m in found]


def normalise(text: str) -> str:
    def repl(m: re.Match) -> str:
        ids = _ids(m.group(1))
        return "".join(f"[{i}]" for i in ids) if ids else m.group(0)

    return _GROUP.sub(repl, text)


def citations(text: str) -> list[str]:
    """Canonical ids cited in text, in order of appearance (duplicates kept)."""
    out: list[str] = []
    for m in _GROUP.finditer(text):
        out += _ids(m.group(1)) or []
    return out
