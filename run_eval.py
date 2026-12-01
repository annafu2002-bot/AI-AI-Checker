"""Measure how well AI-AI Checker catches bad citations.

    python eval/run_eval.py --mode demo                       # offline, demo items only
    python eval/run_eval.py --mode live --provider "OpenAI (GPT)"
    python eval/run_eval.py --mode live --provider "OpenAI (GPT)" --compare "Google (Gemini)"

Each line of test_set.jsonl is a short brief excerpt with one labeled citation:
  accurate | fabricated | misattributed | misquoted | mischaracterized | wrong_pin
A citation counts as FLAGGED if the tool marks it RED (strict) or RED/YELLOW
(lenient). GRAY ("could not verify") is reported separately as a coverage gap.

--compare runs a second verifier and reports how often the two models agree
(Cohen's kappa) — evidence for or against the "neutral second model" idea.

Grow the test set before drawing conclusions: add fabricated citations from
documented sanctions cases (e.g. Damien Charlotin's AI Hallucination Cases
database) and accurate citations from real filed briefs.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from checker.courtlistener import CourtListenerClient  # noqa: E402
from checker.demo import DemoJudge, DemoSource  # noqa: E402
from checker.judge import PROVIDERS, Judge, LLMClient, new_session_id  # noqa: E402

SESSION_ID = new_session_id()  # one provider session for the whole evaluation run
from checker.pipeline import check_brief  # noqa: E402

KEY_ENV = {"Anthropic (Claude)": "ANTHROPIC_API_KEY", "OpenAI (GPT)": "OPENAI_API_KEY",
           "Google (Gemini)": "GEMINI_API_KEY", "Other (OpenAI-compatible)": "OPENAI_COMPAT_API_KEY"}


def make_judge(provider: str | None, model: str | None, samples: int, base_url: str | None = None):
    if not provider:
        return None
    key = os.environ.get(KEY_ENV[provider], "")
    if not key:
        sys.exit(f"Set {KEY_ENV[provider]} to use {provider}.")
    return Judge(LLMClient(provider, key, model, base_url=base_url, session_id=SESSION_ID), samples=samples)


def item_result(item, source, judge):
    report = check_brief(item["text"], source, judge)
    case = next((c for c in report.cases if c.citation == item["cite"]), None)
    if case is None:
        return "MISSED_EXTRACTION", None, ""
    verdicts = [m.verdict["verdict"] for m in case.mentions if m.verdict]
    reasons = " | ".join(f.message for f in case.findings) + " | " + " | ".join(
        f.message for m in case.mentions for f in m.findings)
    return case.level, (verdicts[0] if verdicts else None), reasons[:500]


def kappa(a: list[str], b: list[str]) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(a) | set(b)) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def metrics(rows, flag_levels):
    tp = sum(1 for r in rows if r["label"] != "accurate" and r["level"] in flag_levels)
    fn = sum(1 for r in rows if r["label"] != "accurate" and r["level"] not in flag_levels)
    fp = sum(1 for r in rows if r["label"] == "accurate" and r["level"] in flag_levels)
    tn = sum(1 for r in rows if r["label"] == "accurate" and r["level"] not in flag_levels)
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * p * r / (p + r) if p + r else float("nan")
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=p, recall=r, f1=f1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["demo", "live"], default="demo")
    ap.add_argument("--provider", choices=list(PROVIDERS), help="verifier model provider (live mode)")
    ap.add_argument("--model", help="override model id")
    ap.add_argument("--compare", choices=list(PROVIDERS), help="second verifier, for agreement stats")
    ap.add_argument("--base-url", help="base URL for 'Other (OpenAI-compatible)', e.g. OpenCode Go")
    ap.add_argument("--compare-model", help="model id for the --compare verifier")
    ap.add_argument("--samples", type=int, default=1, help="self-consistency runs per check")
    ap.add_argument("--data", default=str(ROOT / "eval" / "test_set.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "eval" / "results.csv"))
    args = ap.parse_args()

    items = [json.loads(line) for line in open(args.data) if line.strip()]
    if args.mode == "demo":
        items = [i for i in items if i.get("demo")]
        source, judge, judge2 = DemoSource(), DemoJudge(), None
    else:
        token = os.environ.get("COURTLISTENER_TOKEN") or sys.exit("Set COURTLISTENER_TOKEN.")
        source = CourtListenerClient(token, cache_dir=ROOT / ".cache" / "courtlistener")
        judge = make_judge(args.provider, args.model, args.samples, args.base_url)
        judge2 = make_judge(args.compare, args.compare_model, args.samples, args.base_url)

    rows = []
    for it in items:
        level, verdict, reasons = item_result(it, source, judge)
        row = dict(id=it["id"], label=it["label"], cite=it["cite"], level=level, verdict=verdict or "",
                   reasons=reasons)
        if judge2:
            row["level_2"], row["verdict_2"], _ = item_result(it, source, judge2)
        rows.append(row)
        print(f"{it['id']:>8}  {it['label']:<17} -> {level:<6} {verdict or ''}")

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"\n{len(rows)} citations ({Counter(r['label'] for r in rows)})")
    for name, levels in (("strict (RED only)", {"RED"}), ("lenient (RED or YELLOW)", {"RED", "YELLOW"})):
        m = metrics(rows, levels)
        print(f"{name:<24} precision {m['precision']:.2f}  recall {m['recall']:.2f}  F1 {m['f1']:.2f}  "
              f"(TP {m['tp']} FP {m['fp']} FN {m['fn']} TN {m['tn']})")
    gray = sum(1 for r in rows if r["level"] == "GRAY")
    print(f"Could not verify (GRAY): {gray}/{len(rows)}")
    print("Recall by error type:")
    for lab in sorted({r["label"] for r in rows} - {"accurate"}):
        sub = [r for r in rows if r["label"] == lab]
        print(f"   {lab:<17} {sum(r['level'] == 'RED' for r in sub)}/{len(sub)} flagged RED")
    if judge2:
        a = [r["verdict"] or "NONE" for r in rows]
        b = [r["verdict_2"] or "NONE" for r in rows]
        print(f"Verifier agreement: {sum(x == y for x, y in zip(a, b))}/{len(a)}, Cohen's kappa {kappa(a, b):.2f}")
    print(f"Per-item results written to {args.out}")


if __name__ == "__main__":
    main()
