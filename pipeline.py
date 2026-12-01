"""Orchestrates the checks and turns them into flags a lawyer can act on.

Flag levels
  RED     likely fabricated or misrepresented — do not file without fixing
  YELLOW  needs a human look
  GREEN   checks passed
  GRAY    could not be verified automatically (not proof of a problem)
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
from typing import Callable, Protocol

from rapidfuzz import fuzz

from .courtlistener import cluster_summary
from .extract import CitedCase, Mention, extract_citations
from .pages import PageMap, paginate, parse_pin
from .quotes import QUOTE_CLOSE, QUOTE_FOUND, locate_quote, quote_match
from .retrieval import top_passages

RANK = {"RED": 3, "YELLOW": 2, "GRAY": 1, "GREEN": 0}
INFO = "INFO"  # a note that doesn't affect a citation's colour


class CaseLawSource(Protocol):
    def lookup(self, citation_keys: list[str]) -> dict[str, dict]: ...
    def opinion_text(self, cluster: dict) -> str: ...


@dataclass
class Finding:
    level: str
    check: str  # existence | name | year | quote | pin | substance
    message: str


@dataclass
class MentionResult:
    mention_id: str
    kind: str
    matched_text: str
    proposition: str
    start: int = 0
    end: int = 0
    level: str = "GREEN"
    findings: list[Finding] = field(default_factory=list)
    quote_scores: dict[str, float] = field(default_factory=dict)
    pin_cite: str | None = None
    verdict: dict | None = None
    passages: list[str] = field(default_factory=list)


@dataclass
class CaseResult:
    citation: str
    case_name_in_brief: str | None
    year_in_brief: str | None
    court_in_brief: str | None
    lookup_status: int | None
    matched_case: dict | None
    level: str = "GREEN"
    findings: list[Finding] = field(default_factory=list)
    mentions: list[MentionResult] = field(default_factory=list)
    case_id: str = ""            # stable id: "<citation>|<case name>"
    source: str = ""             # where the opinion text came from ("CourtListener", "Uploaded: x.pdf")
    accessed: bool = False       # True if we had the opinion text to check against
    access_reason: str = ""      # why not, when accessed is False
    confirmed_manually: bool = False  # user ticked "confirmed in Westlaw/Lexis"
    pagination: str = ""         # whether the opinion copy had reporter page numbers


@dataclass
class Report:
    cases: list[CaseResult]
    verifier: str | None
    counts: dict[str, int]
    overall: str
    notes: list[str]
    text: str = ""  # normalized brief text; mention offsets refer to it

    def to_dict(self) -> dict:
        return asdict(self)


def _worst(levels) -> str:
    levels = [lvl for lvl in levels if lvl in RANK]  # INFO notes don't change the colour
    return max(levels, key=lambda l: RANK[l]) if levels else "GREEN"


_GENERIC = {"inc", "co", "corp", "ltd", "llc", "lp", "llp", "plc", "sa", "ag", "na", "company", "corporation",
            "the", "of", "and", "a", "an", "et", "al", "in", "re", "ex", "rel", "for", "airlines", "air", "lines",
            "bank", "ins", "insurance", "assn", "ass'n", "int'l", "nat'l", "dep't", "dept"}


def _parties(name: str) -> list[str]:
    import re

    parts = re.split(r"\s+v\.?\s+|\s+vs\.?\s+", name.lower())
    out = []
    for p in parts:
        toks = [t for t in re.findall(r"[a-z0-9']+", p) if t not in _GENERIC]
        if toks:
            out.append(" ".join(toks))
    return out


def _name_score(brief_name: str | None, cluster: dict) -> float:
    """0-100: how well the brief's case name matches the case at that citation.

    Compares party by party, ignoring generic words ("Inc.", "Airlines"), so
    "Miller v. United Airlines" does not match "Eastern Airlines v. Floyd"
    just because both contain "Airlines, Inc.".
    """
    if not brief_name:
        return 100.0
    names = [n for n in (cluster.get("case_name"), cluster.get("case_name_full"),
                         cluster.get("case_name_short")) if n]
    if not names:
        return 0.0
    brief_parties = _parties(brief_name)
    best = 0.0
    for n in names:
        cl_parties = _parties(n)
        if not brief_parties or not cl_parties:
            best = max(best, fuzz.token_set_ratio(brief_name.lower(), n.lower()))
            continue
        per_party = [max(_party_score(bp, cp) for cp in cl_parties) for bp in brief_parties]
        score = sum(per_party) / len(per_party)
        if min(per_party) < 40:  # one party is simply different (U.S. v. Smith vs U.S. v. Jones)
            score = min(score, 50.0)
        best = max(best, score)
    return best


def _party_score(a: str, b: str) -> float:
    # acronyms: "nlrb" vs "national labor relations board"
    for short, long in ((a, b), (b, a)):
        if " " not in short and len(short) >= 2 and "".join(w[0] for w in long.split()) == short:
            return 100.0
    return fuzz.token_set_ratio(a, b)


def case_id_of(case: CitedCase) -> str:
    return f"{case.key}|{(case.case_name or '').lower()}"


def check_brief(
    raw_text: str,
    source: CaseLawSource,
    judge=None,
    max_llm_checks: int = 40,
    progress: Callable[[float, str], None] | None = None,
    uploads: dict[str, tuple[str, str]] | None = None,
    only_ids: set[str] | None = None,
) -> Report:
    """Check every case citation in a brief.

    uploads:  {case_id: (opinion_text, label)} — opinions the user supplied for cases the
              free database couldn't provide. These are checked against the uploaded text.
    only_ids: if given, check only these cases (used to re-check after uploads).
    """
    progress = progress or (lambda f, m: None)
    uploads = uploads or {}
    progress(0.02, "Finding citations…")
    text, cases = extract_citations(raw_text)
    notes = []
    if not cases:
        return Report([], getattr(judge, "label", None), {}, "GRAY",
                      ["No case citations were found. Statutes and secondary sources aren't checked."], text)
    if only_ids is not None:
        cases = [c for c in cases if case_id_of(c) in only_ids]

    to_lookup = sorted({c.key for c in cases if case_id_of(c) not in uploads})
    lookups = {}
    if to_lookup:
        progress(0.1, f"Looking up {len(to_lookup)} cases in the free case-law database…")
        lookups = source.lookup(to_lookup)

    results: list[CaseResult] = []
    llm_used = 0
    for i, case in enumerate(cases):
        progress(0.15 + 0.8 * i / max(1, len(cases)), f"Checking {case.case_name or case.key}…")
        cid = case_id_of(case)
        if cid in uploads:
            up_text, label = uploads[cid]
            res = _check_case_uploaded(case, up_text, label)
        else:
            res = _check_case(case, lookups.get(case.key, {}), source)
        raw_opinion = res.pop("_opinion_text")
        cr: CaseResult = res["result"]
        cr.case_id = cid
        page_map = paginate(raw_opinion, case.page) if raw_opinion else None
        opinion_text = page_map.text if page_map else ""
        if page_map:
            cr.pagination = page_map.describe()

        for m in case.mentions:
            mr = _check_mention(m, opinion_text, page_map, case.reporter)
            pins = parse_pin(m.pin_cite) if page_map and page_map.has_pages and _same_reporter(m, case) else None
            if judge is not None and opinion_text and llm_used < max_llm_checks \
                    and (m.proposition_window.strip() or m.kind == "full"):
                query = " ".join([m.proposition_window] + m.quotes)
                passages = top_passages(opinion_text, query or (case.case_name or ""), k=4,
                                        page_map=page_map, pin_pages=pins)
                v = judge.verify(case.case_name or "", case.key, m.matched_text, m.proposition_window,
                                 m.surrounding, passages, opinion_text, pin_pages=pins)
                llm_used += 1
                mr.verdict = asdict(v)
                mr.passages = [(f"[page {_pages_str(p.pages)}{' · cited page' if p.on_pin else ''}] " if p.pages
                                else "") + p.text for p in passages]
                _apply_verdict(mr, v, pins)
            elif judge is not None and opinion_text and llm_used >= max_llm_checks:
                mr.findings.append(Finding("GRAY", "substance", "Skipped: per-brief limit on model checks reached."))
            if not opinion_text and not mr.findings:
                mr.findings.append(Finding("GRAY", "substance",
                                           "Not checked: the opinion couldn't be retrieved. Upload a copy in "
                                           "the “Couldn't access” tab to check what it's cited for."))
            mr.level = _worst(f.level for f in mr.findings) if mr.findings else "GREEN"
            cr.mentions.append(mr)

        cr.level = _worst([f.level for f in cr.findings] + [m.level for m in cr.mentions])
        results.append(cr)

    if judge is None:
        notes.append("No verifier model configured: existence, case-name, year and quotation checks only. "
                     "Holdings and facts were NOT checked.")
    progress(1.0, "Done")
    return summarize(Report(results, getattr(judge, "label", None), {}, "GREEN", notes, text))


def summarize(report: Report) -> Report:
    """Recompute the per-level counts and overall result."""
    report.counts = {lvl: sum(1 for r in report.cases if r.level == lvl) for lvl in RANK}
    report.overall = _worst(r.level for r in report.cases) if report.cases else "GRAY"
    return report


def merge_reports(base: Report, update: Report) -> Report:
    """Replace the cases in `base` that were re-checked in `update` (matched by case_id)."""
    merged = copy.deepcopy(base)
    new = {c.case_id: c for c in update.cases}
    merged.cases = [new.get(c.case_id, c) for c in merged.cases]
    if update.verifier and not merged.verifier:
        merged.verifier = update.verifier
    return summarize(merged)


def inaccessible(report: Report) -> list[CaseResult]:
    """Cases whose opinion text we could not get (so holdings/quotes weren't checked)."""
    return [c for c in report.cases if not c.accessed]


def apply_confirmations(report: Report, confirmed_ids: set[str]) -> Report:
    """Record the user's manual 'exists in Westlaw/Lexis' confirmations.

    A confirmation proves existence only. Holdings and quotes stay unchecked until an
    opinion is uploaded, so a confirmed case moves from RED to GRAY, never to GREEN.
    """
    out = copy.deepcopy(report)
    for c in out.cases:
        if c.case_id not in confirmed_ids or c.accessed:
            continue
        c.confirmed_manually = True
        c.findings = [f for f in c.findings if f.check != "existence"]
        c.findings.insert(0, Finding("GRAY", "existence",
                                     "You confirmed this case exists in Westlaw/Lexis. What the brief cites it "
                                     "for hasn't been checked; upload a public copy of the opinion to check it."))
        c.level = _worst([f.level for f in c.findings] + [m.level for m in c.mentions])
    return summarize(out)


def _check_case(case: CitedCase, lk: dict, source: CaseLawSource) -> dict:
    status = lk.get("status")
    cr = CaseResult(case.key, case.case_name, case.year, case.court_hint, status, None)
    opinion_text = ""
    clusters = lk.get("clusters") or []

    if status == 404:
        cr.access_reason = "Not found in the free database. It may be fabricated, or simply not covered."
        cr.findings.append(Finding("RED", "existence",
                                   f"No case found at {case.key}. This is the signature of a fabricated "
                                   "citation (or a typo in volume/page). Pull the case before filing."))
    elif status == 400 or status is None:
        cr.access_reason = f"Reporter not covered by the free database ({case.reporter})."
        cr.findings.append(Finding("GRAY", "existence",
                                   f"Reporter not covered by the free database ({case.reporter}). "
                                   "Westlaw/Lexis-only citations (e.g. WL, LEXIS) and some public-domain "
                                   "formats must be checked by hand. " + (lk.get("error_message") or "")))
    elif status == 300:
        names = "; ".join(cluster_summary(c)["case_name"] for c in clusters[:4])
        cr.access_reason = f"Ambiguous citation: matches several cases ({names})."
        cr.findings.append(Finding("YELLOW", "existence",
                                   f"Citation is ambiguous; it matches several cases ({names})."))
    elif status == 429:
        cr.access_reason = "Not looked up: the free database's rate limit was reached. Try again in a minute."
        cr.findings.append(Finding("GRAY", "existence", "Not looked up: CourtListener rate limit."))

    if status == 200 and clusters:
        # pick the cluster whose name best matches the brief
        best = max(clusters, key=lambda c: _name_score(case.case_name, c))
        summary = cluster_summary(best)
        cr.matched_case = summary
        score = _name_score(case.case_name, best)
        if case.case_name and score < 55:
            cr.findings.append(Finding("RED", "name",
                                       f"Citation points to a different case: {case.key} is "
                                       f"“{summary['case_name']}”, but the brief calls it “{case.case_name}”. "
                                       "AI tools often attach real reporter cites to invented case names."))
        elif case.case_name and score < 80:
            cr.findings.append(Finding("YELLOW", "name",
                                       f"Case name only loosely matches the reporter: “{summary['case_name']}”."))
        filed_year = (summary.get("date_filed") or "")[:4]
        if case.year and filed_year and abs(int(case.year) - int(filed_year)) > 1:
            cr.findings.append(Finding("YELLOW", "year",
                                       f"Brief says {case.year}; the case was decided in {filed_year}."))
        try:
            opinion_text = source.opinion_text(best)
        except Exception as e:  # noqa: BLE001
            cr.findings.append(Finding("GRAY", "substance", f"Could not download opinion text: {e}"))
        if opinion_text:
            cr.accessed, cr.source = True, "CourtListener"
        else:
            cr.access_reason = "Found in the free database, but its opinion text isn't available there."
            cr.findings.append(Finding("GRAY", "substance", "Opinion text unavailable; quotes and holdings not checked."))

    return {"result": cr, "_opinion_text": opinion_text}


def _check_case_uploaded(case: CitedCase, text: str, label: str) -> dict:
    """Checks for a case whose opinion the user uploaded."""
    from .uploads import citation_in_text, name_in_document

    cr = CaseResult(case.key, case.case_name, case.year, case.court_hint, None, None)
    cr.accessed, cr.source = True, f"Uploaded: {label}"
    cr.findings.append(Finding("GREEN", "existence",
                               f"Checked against the opinion you uploaded ({label})."))
    if case.case_name and not name_in_document(case.case_name, text):
        cr.findings.append(Finding("YELLOW", "name",
                                   f"Couldn't find “{case.case_name}” in the uploaded document's caption. "
                                   "Make sure you uploaded the right case."))
    if not citation_in_text(case.key, text):
        cr.findings.append(Finding("GREEN", "name",
                                   f"Note: “{case.key}” doesn't appear in the document (normal for slip "
                                   "opinions, which don't carry reporter page numbers)."))
    return {"result": cr, "_opinion_text": text}


def _same_reporter(m: Mention, case: CitedCase) -> bool:
    return not m.reporter or m.reporter.replace(" ", "") == case.reporter.replace(" ", "")


def _clip(text: str, n: int = 90) -> str:
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + "…"


def _pages_str(pages: list[int]) -> str:
    return str(pages[0]) if len(pages) == 1 else f"{pages[0]}–{pages[-1]}"


def _check_mention(m: Mention, opinion_text: str, page_map: PageMap | None = None,
                   case_reporter: str | None = None) -> MentionResult:
    mr = MentionResult(m.id, m.kind, m.matched_text, m.proposition_window, m.start, m.end)
    if m.pin_cite:
        mr.pin_cite = m.pin_cite
    located: list[tuple[str, int, int]] = []
    if opinion_text:
        for q in m.quotes:
            score = quote_match(q, opinion_text)
            mr.quote_scores[q] = round(score, 1)
            if score < QUOTE_CLOSE:
                mr.findings.append(Finding("RED", "quote",
                                           f"Quoted language not found in the opinion: “{q[:160]}”"))
            elif score < QUOTE_FOUND:
                mr.findings.append(Finding("YELLOW", "quote",
                                           f"Quote is close to but not exactly the opinion's wording ({score:.0f}% match)."))
            if score >= QUOTE_CLOSE:
                loc = locate_quote(q, opinion_text)
                if loc:
                    located.append((q, loc[1], loc[2]))
        mr.findings += _pin_findings(m, page_map, case_reporter, located)
    return mr


def _pin_findings(m: Mention, page_map: PageMap | None, case_reporter: str | None,
                  located: list[tuple[str, int, int]]) -> list[Finding]:
    """Check the pin cite (the specific page) against the opinion's reporter page numbers."""
    if not m.pin_cite:
        return []
    pins = parse_pin(m.pin_cite)
    if pins is None:
        if "*" in m.pin_cite:
            return [Finding(INFO, "pin", f"Pin cite “{m.pin_cite}” uses Westlaw/Lexis star pages, which "
                                         "can't be checked against free sources.")]
        return []
    if m.reporter and case_reporter and m.reporter.replace(" ", "") != case_reporter.replace(" ", ""):
        return [Finding(INFO, "pin", f"Pin page {_pages_str(pins)} refers to a parallel reporter ({m.reporter}); "
                                     "only the reporter in the full citation is checked.")]
    if page_map is None or not page_map.has_pages:
        return [Finding(INFO, "pin", f"Pin page {_pages_str(pins)} not checked: this copy of the opinion has no "
                                     "reporter page numbers.")]
    out = []
    first, last = page_map.first_page, page_map.last_page
    outside = [p for p in pins if (first is not None and p < first) or (last is not None and p > last)]
    if outside:
        out.append(Finding("YELLOW", "pin", f"Pin page {_pages_str(outside)} is outside this opinion, which runs "
                                            f"from page {first} to about {last}."))
    for q, a, b in located:
        qpages = page_map.pages_between(a, b)
        if not qpages:
            continue
        if set(qpages) & set(pins):
            out.append(Finding("GREEN", "pin", f"Quote is on the cited page ({_pages_str(pins)})."))
        else:
            out.append(Finding("YELLOW", "pin", f"The quoted language is on page {_pages_str(qpages)}, not on the "
                                                f"cited page {_pages_str(pins)}. Check the pin cite: “{_clip(q)}”"))
    return out


def _apply_verdict(mr: MentionResult, v, pins: list[int] | None = None) -> None:
    level = {"SUPPORTED": "GREEN", "PARTIALLY_SUPPORTED": "YELLOW", "NOT_SUPPORTED": "RED",
             "CONTRADICTED": "RED", "CANNOT_DETERMINE": "GRAY"}[v.verdict]
    if v.error:
        mr.findings.append(Finding("GRAY", "substance", f"Verifier error: {v.error}"))
        return
    label = v.verdict.replace("_", " ").lower()
    msg = f"Verifier ({v.model}): {label}. {v.explanation}"
    if v.agreement < 1.0:
        msg += f" [Runs disagreed: {', '.join(v.runs)}]"
        if level == "GREEN":
            level = "YELLOW"
    if v.evidence_verified is False:
        msg += " Note: the verifier's supporting quote could not be found in the opinion, so its verdict is unreliable."
        level = _worst([level, "YELLOW"])
    mr.findings.append(Finding(level, "substance", msg))
    if pins and v.pin_supports is False and v.verdict in ("SUPPORTED", "PARTIALLY_SUPPORTED") \
            and not any(f.check == "pin" and f.level == "YELLOW" for f in mr.findings):
        mr.findings.append(Finding("YELLOW", "pin", f"The opinion supports this point, but not on the cited page "
                                                    f"{_pages_str(pins)}, according to the verifier. Check the pin cite."))
    elif pins and v.pin_supports is True and v.verdict in ("SUPPORTED", "PARTIALLY_SUPPORTED") \
            and not any(f.check == "pin" for f in mr.findings):
        mr.findings.append(Finding("GREEN", "pin", f"The cited page ({_pages_str(pins)}) supports this point, "
                                                   "according to the verifier."))
