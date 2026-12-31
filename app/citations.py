"""Parse and normalise [doc#chunk] citations in model output.

Models drift from the requested format: gpt-oss writes 【refunds#2】 (its browsing-citation
habit), others group ids ([refunds#2, returns#1]), add spaces ([refunds # 2]) or change case.
normalise() rewrites every variant to the canonical one-id-per-bracket form, so the reply the
customer sees is consistent and the evals grade what is shown, not the raw text.
"""

import json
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


def drop_unknown(text: str, known: set[str]) -> tuple[str, list[str]]:
    """Remove citations of excerpts that were never retrieved. Returns (text, removed ids).
    Expects normalised text."""
    removed: list[str] = []

    def repl(m: re.Match) -> str:
        ids = _ids(m.group(1))
        if not ids or all(i in known for i in ids):
            return m.group(0)
        removed.extend(i for i in ids if i not in known)
        return "".join(f"[{i}]" for i in ids if i in known)

    out = _GROUP.sub(repl, text)
    if removed:
        out = re.sub(r" +([.,;:!?])", r"\1", out)
    return out, removed


def retrieved_ids(messages: list[dict]) -> set[str]:
    """Ids of every excerpt a search_policies call returned in this conversation."""
    searches: set[str] = set()
    found: set[str] = set()
    for message in messages:
        if isinstance(message["content"], str):
            continue
        for block in message["content"]:
            if block.get("type") == "tool_use" and block.get("name") == "search_policies":
                searches.add(block["id"])
            elif block.get("type") == "tool_result" and block.get("tool_use_id") in searches:
                try:
                    data = json.loads(block["content"])
                except (TypeError, ValueError):
                    continue
                if isinstance(data, dict):
                    data = data.get("result")
                if isinstance(data, list):
                    found.update(d["id"] for d in data if isinstance(d, dict) and "id" in d)
    return found
