"""Turn a Report into downloadable formats (Markdown memo, CSV, JSON)."""
from __future__ import annotations

import csv
import io
import json
from datetime import datetime

from .pipeline import RANK, Report

ICON = {"RED": "🔴", "YELLOW": "🟡", "GREEN": "🟢", "GRAY": "⚪", "INFO": "ℹ️"}
LABEL = {"RED": "Likely fabricated or misrepresented", "YELLOW": "Needs review",
         "GREEN": "Verified", "GRAY": "Could not verify", "INFO": "Note"}


def to_json(report: Report) -> str:
    d = report.to_dict()
    d.pop("text", None)
    return json.dumps(d, indent=2)


def to_csv(report: Report) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["case_level", "citation", "case_name_in_brief", "case_at_citation", "opinion_source",
                "confirmed_by_user", "mention", "mention_level", "check", "finding_level", "finding", "cited_for"])
    for c in report.cases:
        found = (c.matched_case or {}).get("case_name", "")
        base = [c.level, c.citation, c.case_name_in_brief, found, c.source or "not retrieved",
                "yes" if c.confirmed_manually else ""]
        for f in c.findings:
            w.writerow(base + ["", "", f.check, f.level, f.message, ""])
        for m in c.mentions:
            for f in m.findings:
                w.writerow(base + [m.matched_text, m.level, f.check, f.level, f.message, m.proposition])
    return buf.getvalue()


def to_markdown(report: Report, title: str = "Citation check report") -> str:
    lines = [f"# {title}", "",
             f"Generated {datetime.now():%B %d, %Y %I:%M %p} by AI-AI Checker. "
             f"Verifier model: {report.verifier or 'none (mechanical checks only)'}.", ""]
    lines.append("| Result | Cases |")
    lines.append("|---|---|")
    for lvl in ("RED", "YELLOW", "GRAY", "GREEN"):
        lines.append(f"| {ICON[lvl]} {LABEL[lvl]} | {report.counts.get(lvl, 0)} |")
    lines.append("")
    for n in report.notes:
        lines.append(f"> {n}")
    for c in sorted(report.cases, key=lambda c: -RANK[c.level]):
        lines += ["", f"## {ICON[c.level]} {c.case_name_in_brief or '(no case name)'}, {c.citation}"]
        lines.append(f"Opinion source: {c.source or 'not retrieved'}"
                     + (f" · {c.pagination}" if c.pagination else "")
                     + (" · existence confirmed manually in Westlaw/Lexis" if c.confirmed_manually else ""))
        if c.matched_case:
            mc = c.matched_case
            lines.append(f"Case at this citation: [{mc['case_name']}]({mc['url']}) ({mc['date_filed'][:4]})")
        for f in c.findings:
            lines.append(f"- {ICON[f.level]} **{f.check}**: {f.message}")
        for m in c.mentions:
            lines.append(f"- *{m.matched_text}* — cited for: “{m.proposition[:300]}”")
            for f in m.findings:
                lines.append(f"    - {ICON[f.level]} **{f.check}**: {f.message}")
            if m.verdict and m.verdict.get("evidence_quote"):
                ok = m.verdict.get("evidence_verified")
                tag = "found in opinion" if ok else "NOT found in opinion" if ok is False else ""
                lines.append(f"    - Evidence ({tag}): “{m.verdict['evidence_quote'][:400]}”")
    lines += ["", "---", "AI-AI Checker is a research prototype. It does not replace reading the cited "
              "authorities, and a green result is not a guarantee of accuracy."]
    return "\n".join(lines)
