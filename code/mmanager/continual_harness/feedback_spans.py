"""Lossless structural addresses for a single extractive edit. No relevance labels."""
import json

from .storage import InvalidAction


def units(text):
    """Partition even a clipped document. Keep structured records intact when present."""
    decoder = json.JSONDecoder()
    start = cursor = 0
    parts = []
    while cursor < len(text):
        i = text.find("{", cursor)
        if i < 0:
            break
        try:
            _, end = decoder.raw_decode(text, i)
        except ValueError:
            cursor = i + 1
            continue
        if i > start:
            parts.append(text[start:i])
        parts.append(text[i:end])
        cursor = start = end
    if parts:
        if start < len(text):
            parts.append(text[start:])
        # Separators by themselves cannot be nominated as evidence.
        rows, prefix = [], ""
        for part in parts:
            if any(c.isalnum() for c in part):
                rows.append(prefix + part)
                prefix = ""
            else:
                prefix += part
        if rows:
            rows[-1] += prefix
            return rows
    # Split unstructured prose at line or sentence boundaries, never inside numbers.
    rows, start = [], 0
    for i, ch in enumerate(text):
        if ch in "\n。！？" or (ch in ".?!" and text[i+1:i+2].isspace()):
            if text[start:i+1].strip():
                rows.append(text[start:i+1])
                start = i + 1
    if text[start:].strip() or not rows:
        rows.append(text[start:])
    else:
        rows[-1] += text[start:]
    return rows


def index(references):
    """Only role and original text go into the Manager's evidence page."""
    return {k:dict(role=r["role"], units={str(i):s for i,s in enumerate(units(r["text"]),1)})
            for k,r in references.items()}


def excerpt(row, first, last):
    """Bind a range of local unit IDs to absolute source offsets without text matching."""
    source = row["text"]
    parts = units(source)
    if not 1 <= first <= last <= len(parts):
        raise InvalidAction("unresolved_span")
    if first == 1 and last == len(parts):
        return row
    parent, _, span = row["ref"].partition(":")
    start = (int(span.split("-")[0]) if span else 0) + sum(map(len, parts[:first-1]))
    text = "".join(parts[first-1:last])
    return {k:v for k,v in dict(row, ref=f"{parent}:{start}-{start+len(text)}",
                                text=text, complete=False).items() if k != "open_refs"}


def reductions(base):
    """Shorten one source to the envelope of its locked records, or show exact redundancy."""
    refs, keep = base["references"], base["keep"]
    choices = {}
    for key in keep:
        row = refs[key]
        # A quote appearing in a different turn alone does not establish identity.
        alternatives = [k for k in keep if k != key and refs[k]["role"] == row["role"]
                        and row["text"] in refs[k]["text"]]
        if alternatives:
            choices[key] = dict(duplicate_of=alternatives[0])
            continue
        positions = base["locks"][key]
        lo, hi = min(positions), max(positions)
        if lo > 1 or hi < len(base["page"][key]["units"]):
            choices[key] = dict(first=lo, last=hi)
    return choices
