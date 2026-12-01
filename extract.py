"""Step 1: get text out of a brief and find every case citation in it.

Citation *finding* uses eyecite (Free Law Project), a rule-based parser —
the "traditional method" baseline. Years and explanatory parentheticals are
parsed here with our own regexes, because eyecite's attribution of those
fields is unreliable when several citations sit close together.
"""
from __future__ import annotations

import io
import logging
import re
from dataclasses import dataclass, field

from eyecite import get_citations, resolve_citations
from eyecite.models import FullCaseCitation, IdCitation, ShortCaseCitation, SupraCitation

logging.getLogger("eyecite").setLevel(logging.ERROR)  # silence "Unknown overlap case" noise

# ---------------------------------------------------------------- loading ---


def load_text(data: bytes, filename: str) -> str:
    """Return plain text from a .pdf, .docx, or .txt/.md upload."""
    name = filename.lower()
    if name.endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        return "\n\n".join((page.extract_text() or "") for page in reader.pages)
    if name.endswith(".docx"):
        import docx

        document = docx.Document(io.BytesIO(data))
        return "\n\n".join(p.text for p in document.paragraphs)
    return data.decode("utf-8", errors="replace")


def normalize_text(text: str) -> str:
    """Undo common PDF artifacts: hyphenated line breaks, single newlines."""
    text = text.replace("\r", "")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)  # join wrapped lines, keep paragraphs
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


# ------------------------------------------------------------ data model ---


@dataclass
class Mention:
    """One place in the brief where a case is cited (full cite, short cite, Id.)."""

    id: str
    kind: str  # "full" | "short" | "id" | "supra"
    matched_text: str
    start: int
    end: int
    pin_cite: str | None
    proposition_window: str  # text the brief attributes to this citation
    surrounding: str  # wider context handed to the verifier model
    parenthetical: str | None
    quotes: list[str] = field(default_factory=list)
    reporter: str | None = None  # reporter named in this cite (None for "Id.")


@dataclass
class CitedCase:
    """A unique case cited in the brief, with all the places it is mentioned."""

    key: str  # "925 F.3d 1339"
    volume: str
    reporter: str
    page: str
    case_name: str | None
    year: str | None
    court_hint: str | None
    mentions: list[Mention] = field(default_factory=list)


# --------------------------------------------------------------- helpers ---

QUOTE_RE = re.compile(r"[\"“]([^\"“”]{12,}?)[\"”]")
SIGNAL_RE = re.compile(
    r"(?:\b(?:see also|see generally|see, e\.g\.,|see|cf\.|but see|accord|compare|e\.g\.,|quoting|citing)\s*)+$",
    re.IGNORECASE,
)
# "(11th Cir. 2019)" / "(1999)" / "(Tex. App. Sept. 25, 2019)"
COURT_YEAR_RE = re.compile(r"^\s*(?:,\s*[^()]{0,25}?)?\s*\(([^()]*?)((?:1[6-9]|20)\d{2})\)")
PAREN_RE = re.compile(r"^\s*\(((?:[^()]|\([^()]*\))*)\)")


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _same_name(a: str, b: str) -> bool:
    from rapidfuzz import fuzz

    return fuzz.token_set_ratio(a.lower(), b.lower()) >= 70


def _quotes_in(text: str) -> list[str]:
    out = []
    for q in QUOTE_RE.findall(text):
        q = _clean(q).strip(" ,.;")
        if len(q.split()) >= 3:
            out.append(q)
    return out


def _case_name_start(text: str, cite_start: int, plaintiff: str | None) -> int:
    """Index where the case name begins (so it isn't counted as the proposition)."""
    if not plaintiff:
        return cite_start
    window_start = max(0, cite_start - 300)
    idx = text.rfind(plaintiff, window_start, cite_start)
    return idx if idx != -1 else cite_start


def _after_cite(text: str, end: int, limit: int) -> tuple[str | None, str | None, str | None, int]:
    """Parse '(court year)' and an explanatory '(holding that ...)' after a cite."""
    tail = text[end:limit]
    # skip pin cite: ", 161" / ", at *3" / ", 1345-46"
    m = re.match(r"\s*,\s*(?:at\s+)?\*?[\d\-–—,\s*n.]+", tail)
    offset = m.end() if m else 0
    court, year = None, None
    cy = COURT_YEAR_RE.match(tail[offset:])
    if cy:
        court = _clean(cy.group(1)).rstrip(",") or None
        year = cy.group(2)
        offset += cy.end()
    paren = None
    pm = PAREN_RE.match(tail[offset:])
    if pm:
        paren = _clean(pm.group(1))
        offset += pm.end()
    return court, year, paren, end + offset


# ------------------------------------------------------------------ main ---


def extract_citations(raw_text: str) -> tuple[str, list[CitedCase]]:
    """Find case citations and group them by the case they refer to.

    Returns the normalized text (mention offsets refer to it) and the cases.
    """
    text = normalize_text(raw_text)
    cites = get_citations(text)
    resolved = resolve_citations(cites)

    # Sorted list of all citation spans, used to bound context windows.
    spans = sorted(c.span() for c in cites)

    def next_start(end: int) -> int:
        starts = [s for s, e in spans if s >= end]
        return min(starts) if starts else len(text)

    # where each citation's trailing "(court year) (parenthetical)" clause ends
    clause_ends = [_after_cite(text, e, next_start(e))[3] for s, e in spans]

    def prev_end(start: int) -> int:
        ends = [ce for (s, e), ce in zip(spans, clause_ends) if e <= start]
        return min(max(ends), start) if ends else 0

    cases: dict[str, CitedCase] = {}
    counter = 0
    for resource, members in resolved.items():
        full = resource.citation
        if not isinstance(full, FullCaseCitation):
            continue
        g = full.groups
        key = f"{g.get('volume')} {g.get('reporter')} {g.get('page')}"
        md = full.metadata
        name = None
        if md.plaintiff and md.defendant:
            name = f"{md.plaintiff} v. {md.defendant}"
        elif md.defendant:
            name = md.defendant
        # Group by citation AND name: the same reporter cite under two different
        # case names is itself a warning sign, so keep them apart.
        group_key = f"{key}|{(name or '').lower()}"
        case = cases.get(group_key)
        if case is None:
            for gk, existing in cases.items():
                if existing.key == key and (not name or not existing.case_name
                                            or _same_name(name, existing.case_name)):
                    case = existing
                    break
        if case is None:
            case = CitedCase(
                key=key,
                volume=str(g.get("volume")),
                reporter=str(g.get("reporter")),
                page=str(g.get("page")),
                case_name=name,
                year=None,
                court_hint=None,
            )
            cases[group_key] = case

        for c in sorted(members, key=lambda x: x.span()[0]):
            start, end = c.span()
            kind = {
                FullCaseCitation: "full",
                ShortCaseCitation: "short",
                IdCitation: "id",
                SupraCitation: "supra",
            }.get(type(c), "other")
            plaintiff = getattr(c.metadata, "plaintiff", None) if kind == "full" else None
            name_start = _case_name_start(text, start, plaintiff)
            if kind == "short" and getattr(c.metadata, "antecedent_guess", None):
                idx = text.rfind(c.metadata.antecedent_guess, max(0, start - 80), start)
                name_start = idx if idx != -1 else start

            court, year, paren, after = _after_cite(text, end, next_start(end))
            if kind == "full" and case.year is None:
                case.year, case.court_hint = year, court

            # Proposition: text between the previous citation clause and this one,
            # cut at the paragraph start and capped in length.
            left = max(prev_end(start), text.rfind("\n\n", 0, name_start) + 1, name_start - 700)
            window = text[left:name_start]
            # drop leftover "(1999)." / pin cites from the previous citation
            window = re.sub(r"^[\s,;.\d\-–*]*(?:at\s+[\d*\-–]+)?\s*(?:\([^()]*\))*[\s.;,]*", "", window)
            window = SIGNAL_RE.sub("", _clean(window)).strip(" ,;")
            if paren:
                window = f"{window} [Parenthetical: {paren}]".strip()

            surrounding = _clean(text[max(0, start - 900): min(len(text), after + 400)])
            pin = getattr(c.metadata, "pin_cite", None)
            counter += 1
            case.mentions.append(
                Mention(
                    id=f"m{counter}",
                    kind=kind,
                    matched_text=c.matched_text(),
                    start=start,
                    end=end,
                    pin_cite=pin,
                    proposition_window=window,
                    surrounding=surrounding,
                    parenthetical=paren,
                    quotes=_quotes_in(window),
                    reporter=(c.groups or {}).get("reporter") if kind in ("full", "short") else None,
                )
            )

    ordered = sorted(cases.values(), key=lambda c: min(m.start for m in c.mentions))
    return text, ordered
