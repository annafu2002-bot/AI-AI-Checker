"""Deterministic check: does quoted language actually appear in the opinion?

No AI involved — fuzzy string matching (rapidfuzz) after normalising quote
marks, whitespace, bracketed alterations and ellipses. Used both on quotes in
the brief and on the evidence the verifier model claims to have found, so
the checker model can't hallucinate its own support.
"""
from __future__ import annotations

import re

from rapidfuzz import fuzz


def _norm(s: str) -> str:
    s = s.lower()
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    s = re.sub(r"\[[^\]]{0,20}\]", " ", s)  # [a], [the Convention]
    s = re.sub(r"[^a-z0-9'\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def quote_match(quote: str, source: str) -> float:
    """Best match score 0-100 for `quote` inside `source` (ellipses split it)."""
    norm_source = _norm(source)
    segments = [seg for seg in re.split(r"\.\s?\.\s?\.|…", quote) if len(_norm(seg).split()) >= 3]
    if not segments:
        segments = [quote]
    scores = []
    for seg in segments:
        ns = _norm(seg)
        if not ns:
            continue
        if ns in norm_source:
            scores.append(100.0)
            continue
        # partial_ratio_alignment slides the quote along the source text
        res = fuzz.partial_ratio_alignment(ns, norm_source, score_cutoff=0)
        scores.append(res.score if res else 0.0)
    return min(scores) if scores else 0.0


QUOTE_FOUND = 90.0
QUOTE_CLOSE = 75.0


_ASCII = set("abcdefghijklmnopqrstuvwxyz0123456789'")


def _norm_with_map(s: str) -> tuple[str, list[int]]:
    """Same normalisation as _norm, plus a map from normalised index -> original index."""
    out, idx, space = [], [], True
    for i, ch in enumerate(s.lower()):
        ch = {"’": "'", "‘": "'"}.get(ch, ch)
        if ch in _ASCII:
            out.append(ch)
            idx.append(i)
            space = False
        elif not space:
            out.append(" ")
            idx.append(i)
            space = True
    return "".join(out), idx


def locate_quote(quote: str, source: str) -> tuple[float, int, int] | None:
    """Best match of `quote` in `source`: (score, start, end) in ORIGINAL source offsets.

    With ellipses, start is where the first segment matches and end where the last one does.
    """
    norm_source, idx = _norm_with_map(source)
    if not idx:
        return None
    segments = [seg for seg in re.split(r"\.\s?\.\s?\.|…", quote) if len(_norm(seg).split()) >= 3] or [quote]
    spans, scores = [], []
    for seg in segments:
        ns = _norm(seg)
        if not ns:
            continue
        pos = norm_source.find(ns)
        if pos != -1:
            scores.append(100.0)
            spans.append((pos, pos + len(ns)))
            continue
        res = fuzz.partial_ratio_alignment(ns, norm_source, score_cutoff=0)
        if res is None:
            return None
        scores.append(res.score)
        spans.append((res.dest_start, res.dest_end))
    if not spans:
        return None
    a = idx[min(len(idx) - 1, spans[0][0])]
    b = idx[min(len(idx) - 1, max(spans[-1][1] - 1, spans[-1][0]))] + 1
    return min(scores), a, b
