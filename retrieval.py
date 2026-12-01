"""Step 3: find the passages of the opinion most relevant to what the brief says.

This is nearest-neighbour (k-NN) retrieval over TF-IDF vectors: the brief's
proposition is a query vector, each opinion passage is a point, and we keep
the k passages with the highest cosine similarity. Only those passages go to
the verifier model (retrieval-augmented generation), which keeps it grounded
in the actual opinion and keeps cost down.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class Passage:
    index: int
    text: str
    score: float
    start: int = 0
    end: int = 0
    pages: list[int] | None = None   # reporter pages this passage spans, if known
    on_pin: bool = False              # lies on a page the brief pin-cites


def chunk_spans(text: str, target: int = 1100, overlap: int = 200) -> list[tuple[int, int]]:
    """Split text into ~target-character chunks, as (start, end) offsets into `text`."""
    paras = [(m.start(), m.end()) for m in re.finditer(r"\S(?:.*?\S)?(?=\s*\n\s*\n|\s*$)", text, re.S)]
    if len(paras) <= 1:
        step = target - overlap
        return [(i, min(len(text), i + target)) for i in range(0, max(1, len(text) - overlap), step)]
    chunks, cur = [], None
    for a, b in paras:
        if cur is None:
            cur = [a, b]
        elif b - cur[0] > target:
            chunks.append(tuple(cur))
            cur = [max(cur[0], cur[1] - overlap) if cur[1] - overlap > cur[0] else a, b]
            if b - cur[0] > target * 2:  # a very long paragraph: cut it into windows
                for i in range(cur[0], b, target - overlap):
                    chunks.append((i, min(b, i + target)))
                cur = None
        else:
            cur[1] = b
    if cur:
        chunks.append(tuple(cur))
    return chunks


def chunk_opinion(text: str, target: int = 1100, overlap: int = 200) -> list[str]:
    return [re.sub(r"\s+", " ", text[a:b]).strip() for a, b in chunk_spans(text, target, overlap)]


def top_passages(opinion_text: str, query: str, k: int = 4, page_map=None,
                 pin_pages: list[int] | None = None) -> list[Passage]:
    """k most relevant passages; if pin pages are known, the best passages from those
    pages are always included (and flagged on_pin) so the verifier sees the cited page."""
    spans = chunk_spans(opinion_text)
    texts = [re.sub(r"\s+", " ", opinion_text[a:b]).strip() for a, b in spans]
    if not texts:
        return []
    if query.strip():
        vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        matrix = vec.fit_transform(texts + [query])
        sims = cosine_similarity(matrix[-1], matrix[:-1]).ravel()
    else:
        sims = [0.0] * len(texts)
    pages = [page_map.pages_between(a, b) if page_map is not None and page_map.has_pages else None
             for a, b in spans]
    on_pin = [bool(pin_pages and pg and set(pg) & set(pin_pages)) for pg in pages]
    order = sorted(range(len(texts)), key=lambda i: -sims[i])
    pin_best = [i for i in order if on_pin[i]][:2]        # always show the cited page(s)
    overall = [i for i in order if i not in pin_best][:k]   # plus the k best anywhere
    chosen = pin_best + overall
    return [Passage(i, texts[i], float(sims[i]), spans[i][0], spans[i][1], pages[i], on_pin[i])
            for i in sorted(chosen)]
