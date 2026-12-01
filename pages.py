"""Reporter page numbers ("star pagination") inside opinion text, and pin-cite parsing.

Printed reporters break an opinion across numbered pages. Online copies mark where each
page begins: "*405" in plain text, <span class="star-pagination">*405</span> in
CourtListener's HTML, or <page-number label="405"> in Harvard Caselaw Access Project XML.
An opinion printed in several reporters (U.S., S. Ct., L. Ed.) carries one series of
markers per reporter ("*405", "**1234", ...).

The CourtListener client converts the HTML/XML markers into neutral tokens like
"⟦s1:405⟧" (series s1, page 405). `paginate()` removes the tokens (or detects plain
"*405" markers in uploaded text), keeps the series that belongs to the cited reporter,
and returns clean text plus a map from character offsets to page numbers.
"""
from __future__ import annotations

import re
from bisect import bisect_right
from dataclasses import dataclass, field

TOKEN_RE = re.compile(r"[ \t]*⟦([a-z]\d+):(\d{1,5})⟧[ \t]*")
# plain-text star paging: "*405", "**1234", "[*405]" — not footnote stars, not "at *3" WL pages
PLAIN_RE = re.compile(r"(?<![\w*\]])\[?(\*{1,3})(\d{1,5})\]?(?![\d,.]?\d)")


def marker_token(series: str, page: int | str) -> str:
    return f" ⟦{series}:{page}⟧ "


@dataclass
class PageMap:
    text: str                                   # opinion text with page markers removed
    first_page: int | None                      # page on which the opinion starts
    markers: list[tuple[int, int]] = field(default_factory=list)  # (offset in text, page)

    @property
    def has_pages(self) -> bool:
        return bool(self.markers)

    @property
    def last_page(self) -> int | None:
        return self.markers[-1][1] if self.markers else self.first_page

    def page_at(self, offset: int) -> int | None:
        if not self.markers:
            return None
        i = bisect_right([o for o, _ in self.markers], offset) - 1
        return self.markers[i][1] if i >= 0 else (self.first_page or self.markers[0][1] - 1)

    def pages_between(self, start: int, end: int) -> list[int]:
        a, b = self.page_at(start), self.page_at(max(start, end - 1))
        if a is None or b is None:
            return []
        return list(range(a, b + 1)) if b >= a else [a]

    def span_of_pages(self, pages: list[int]) -> list[tuple[int, int]]:
        """Character ranges of the text that lie on the given pages."""
        if not self.markers:
            return []
        bounds = [(0, self.first_page or self.markers[0][1] - 1)] + self.markers
        out = []
        for i, (off, pg) in enumerate(bounds):
            end = bounds[i + 1][0] if i + 1 < len(bounds) else len(self.text)
            if pg in pages:
                out.append((off, end))
        return out

    def describe(self) -> str:
        if not self.markers:
            return "no reporter page numbers in this copy"
        return f"page numbers {self.first_page or self.markers[0][1] - 1}–{self.last_page} found"


def _strip_tokens(raw: str) -> tuple[str, list[tuple[int, str, int]]]:
    out, found, pos, length = [], [], 0, 0
    for m in TOKEN_RE.finditer(raw):
        chunk = raw[pos:m.start()]
        out.append(chunk)
        length += len(chunk)
        out.append(" ")
        found.append((length + 1, m.group(1), int(m.group(2))))
        length += 1
        pos = m.end()
    out.append(raw[pos:])
    return "".join(out), found


def _plain_matches(raw: str) -> list[tuple[int, int, str, int]]:
    return [(m.start(), m.end(), f"s{len(m.group(1))}", int(m.group(2))) for m in PLAIN_RE.finditer(raw)]


def _remove_spans(raw: str, spans: list[tuple[int, int, int]]) -> tuple[str, list[tuple[int, int]]]:
    """Remove (start, end, page) spans from raw; return clean text and (offset, page) markers."""
    out, markers, pos, length = [], [], 0, 0
    for a, b, pg in sorted(spans):
        chunk = raw[pos:a]
        out.append(chunk)
        length += len(chunk)
        markers.append((length, pg))
        pos = b
    out.append(raw[pos:])
    return "".join(out), markers


def _choose_series(found: list[tuple[int, str, int]], first_page: int | None) -> list[tuple[int, int]]:
    series: dict[str, list[tuple[int, int]]] = {}
    for off, s, pg in found:
        series.setdefault(s, []).append((off, pg))
    best, best_key = [], None
    for s, marks in series.items():
        if first_page is not None:  # ignore numbers that can't be pages of this opinion (e.g. "at *3")
            marks = [(o, p) for o, p in marks if first_page <= p <= first_page + 600]
        if not marks:
            continue
        pages = [p for _, p in marks]
        if len(pages) > 1:
            rising = sum(b >= a for a, b in zip(pages, pages[1:])) / (len(pages) - 1)
            if rising < 0.8:
                continue
        if first_page is not None:
            if not (first_page <= pages[0] <= first_page + 60) or max(pages) > first_page + 600:
                continue
            key = (abs(pages[0] - (first_page + 1)), -len(pages))
        else:
            key = (0, -len(pages))
        if best_key is None or key < best_key:
            best, best_key = marks, key
    # drop out-of-order strays
    kept = []
    for off, pg in best:
        if not kept or pg >= kept[-1][1]:
            kept.append((off, pg))
    return kept


def paginate(raw: str, first_page: int | str | None = None) -> PageMap:
    """Clean text + page map for the reporter whose case starts at `first_page`."""
    fp = int(first_page) if first_page is not None and str(first_page).isdigit() else None
    text, found = _strip_tokens(raw)
    if found:
        markers = _choose_series(found, fp)
    else:  # plain "*405" markers (uploads, plain_text field): remove only the chosen series
        matches = _plain_matches(raw)
        chosen = _choose_series([(a, s, pg) for a, b, s, pg in matches], fp)
        keep = {a for a, _ in chosen}
        if len(chosen) < 2:  # a single "*12" in plain text is too weak a signal
            text, markers = raw, []
        else:
            text, markers = _remove_spans(raw, [(a, b, pg) for a, b, s, pg in matches if a in keep])
    return PageMap(text=text, first_page=fp if fp is not None else (markers[0][1] - 1 if markers else None),
                   markers=markers)


# ------------------------------------------------------------- pin cites ---

def parse_pin(pin: str | None) -> list[int] | None:
    """'405' -> [405]; 'at 405-06' -> [405, 406]; '1345–46' -> [1345, 1346];
    '405 n.5' -> [405]; '405, 407' -> [405, 407]. Westlaw star pages ('at *3') -> None."""
    if not pin or "*" in pin:
        return None
    s = re.sub(r"\bn+\.\s*\d+", "", pin.lower()).replace("at", " ")
    pages: set[int] = set()
    for part in s.split(","):
        m = re.search(r"(\d+)\s*(?:[-–—]\s*(\d+))?", part)
        if not m:
            continue
        a = int(m.group(1))
        b = m.group(2)
        if b:
            b_full = int(m.group(1)[: len(m.group(1)) - len(b)] + b) if len(b) < len(m.group(1)) else int(b)
            if b_full >= a and b_full - a <= 50:
                pages.update(range(a, b_full + 1))
                continue
        pages.add(a)
    return sorted(pages) or None
