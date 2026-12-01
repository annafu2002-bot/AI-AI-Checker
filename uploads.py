"""Match opinions the user uploads to the citations that the free database couldn't supply.

Matching uses two signals:
  1. the reporter citation ("925 F.3d 1339") appearing in the document, and
  2. the parties' names appearing near the top of the document (the caption).
The user can always override the match in the app.
"""
from __future__ import annotations

import re

from rapidfuzz import fuzz

from .pipeline import CaseResult, _parties

HEADER_CHARS = 4000  # captions sit at the top of an opinion


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9.\s]", " ", s.lower())).strip()


def citation_in_text(citation: str, text: str) -> bool:
    """True if '925 F.3d 1339' (allowing spacing variants like 'F. 3d') appears in the text."""
    parts = citation.split(" ")
    if len(parts) < 3:
        return False
    volume, page = parts[0], parts[-1]
    reporter = r"\s*".join(re.escape(ch) for ch in "".join(parts[1:-1]).replace(" ", ""))
    return re.search(rf"\b{re.escape(volume)}\s+{reporter}\s+{re.escape(page)}\b", text) is not None


def name_in_document(case_name: str, text: str) -> bool:
    """True if each party's distinctive name appears in the document's opening."""
    header = _norm(text[:HEADER_CHARS])
    parties = _parties(case_name)
    if not parties:
        return True
    hits = [fuzz.partial_ratio(p, header) >= 85 for p in parties]
    return all(hits) if len(hits) <= 2 else sum(hits) >= 2


def match_score(case: CaseResult, text: str) -> float:
    score = 0.0
    if citation_in_text(case.citation, text):
        score += 60
    if case.case_name_in_brief:
        header = _norm(text[:HEADER_CHARS])
        parties = _parties(case.case_name_in_brief)
        if parties:
            score += 40 * sum(fuzz.partial_ratio(p, header) >= 85 for p in parties) / len(parties)
    return score


def best_match(text: str, cases: list[CaseResult], threshold: float = 40) -> tuple[str | None, float]:
    """Return (case_id, score) of the most likely case for this document, or (None, score)."""
    scored = sorted(((match_score(c, text), c.case_id) for c in cases), reverse=True)
    if not scored or scored[0][0] < threshold:
        return None, scored[0][0] if scored else 0.0
    return scored[0][1], scored[0][0]
